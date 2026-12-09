"""Command-line entry point: `uv run python src/main.py <command>`.

Pipeline stages (what dvc.yaml runs; each also works by hand):
    validate        ingestion contract -> reports/validation.json (exit 1 on failure)
    prepare         model-input contract, clean + split -> data/processed/{train,test}.csv
    train           fit -> models/model.joblib, log an MLflow run -> models/run.json
    evaluate        metrics/metrics.json + metrics/slices.json, logged onto the same run
    gate            acceptance criteria -> reports/gate.json (exit 1 on NO-GO)

Everything else:
    make-data --version {1,2}   build a dataset version from the IBM download
    sweep                       log one MLflow run per hyperparameter setting
    register                    register the model + set the alias (only on a GO)
    baseline                    refresh metrics/baseline.json from the @alias champion
    measure                     the numbers the thresholds are derived from
    demo-data-gate              plant bad rows, show dvc repro refusing, restore
    demo-model-gate             make the model worse, show gate + register refusing, restore
    runs-for-data [--md5 MD5]   list runs trained on a data version (default: current)
    chain                       walk alias -> version -> run -> commit -> data md5

Orchestration (HW3, needs the Prefect server from compose.yaml):
    flow [--pull] [--push] [--register] [--require-committed]
                                the training flow, run manually
    flow --scheduled            the same flow with exactly the deployment's parameters
    serve [--cron CRON]         create the deployment and execute its scheduled runs
    history                     flow/task runs by state, retried tasks, deployments
    runs [--last N]             the last N run records (reports/flow_runs.jsonl)
    registry                    every registered version, its run and the alias

Serving, rollout and monitoring (HW4; the Makefile wraps these):
    serve-api [--port P]        the FastAPI service with uvicorn (default port 5641)
    bake-info                   the provenance `make image` bakes, as KEY=value lines
    model-publish --store-version vN [--force]
                                copy the current model into model-store/vN (GO only)
    model-publish-variant --store-version vN --set train.C=0.1 [--set ...] [--force]
                                retrain with other params, publish, restore the commit
    store-list                  the store's versions and their gate verdicts
    release-check               is release.yaml complete?
    release-value --key K       one value from release.yaml (for the Makefile)
    smoke [--url U] [--host H] [--store-version vN] [--min-spread X]
                                the smoke test; in-process against a store version
                                without --url. Exits 1 unless every check passes
    split-measure --url U --requests N --declared P
                                count which version/revision answered (in the cluster)
    loadtest --url U --requests N --concurrency-levels 1,4,16
    traffic --url U --from CSV [--limit N] [--rate R]
                                POST the rows of a CSV to a running service
    metrics-show                /metrics after a few in-process requests
    slo-budget                  the SLO's error budget, with the arithmetic
    drift-report                Evidently: reference (train split) vs prediction log
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import load_settings


def cmd_validate(settings, args) -> None:
    from .pipeline import GateRefused, validate
    from .validation import format_validation

    try:
        report = validate(settings)
    except GateRefused:
        print(format_validation(json.loads(settings.validation_path.read_text(encoding="utf-8"))))
        raise
    print(format_validation(report))


def cmd_prepare(settings, args) -> None:
    from .pipeline import prepare

    print(json.dumps(prepare(settings), indent=2))


def cmd_gate(settings, args) -> None:
    from .gates import format_gate
    from .pipeline import GateRefused, gate

    report = gate(settings)
    print(format_gate(report))
    if report["verdict"] != "GO":
        raise GateRefused("model gate: NO-GO")


def cmd_baseline(settings, args) -> None:
    from .registry import refresh_baseline

    baseline = refresh_baseline(settings)
    src = baseline["source"]
    print(f"metrics/baseline.json <- {src['model']}@{src['alias']} "
          f"(version {src['version']}, run {src['run_id']})")
    print(json.dumps(baseline["metrics"], indent=2))


def cmd_measure(settings, args) -> None:
    import joblib
    import pandas as pd

    from .data import features_and_target
    from .measure import bootstrap, trivial_predictors

    test = pd.read_csv(settings.processed_dir / "test.csv", dtype={"SeniorCitizen": str})
    x, y = features_and_target(test)
    model = joblib.load(settings.model_path)
    print(f"test set: {len(y)} rows, {int(y.sum())} churners ({y.mean():.4f})")
    print("trivial predictors:", json.dumps(trivial_predictors(y), indent=2))
    print("bootstrap (1000 resamples) of the current model:",
          json.dumps(bootstrap(y, model.predict(x), model.predict_proba(x)[:, 1]), indent=2))


def cmd_demo_data_gate(settings, args) -> None:
    from .demos import demo_data_gate

    sys.exit(demo_data_gate(settings))


def cmd_demo_model_gate(settings, args) -> None:
    from .demos import demo_model_gate

    sys.exit(demo_model_gate(settings))


def cmd_train(settings, args) -> None:
    from .pipeline import train

    result = train(settings)
    if result["run_id"]:
        print(f"trained {result['family']}; MLflow run {result['run_id']}")
    else:
        print(f"trained {result['family']}; MLflow not reachable, no run logged")


def cmd_evaluate(settings, args) -> None:
    from .pipeline import evaluate

    print(json.dumps(evaluate(settings)["metrics"], indent=2))


def cmd_make_data(settings, args) -> None:
    from .datasets import build_version, download_source

    source = download_source(settings.source_path)
    rows = build_version(args.version, source, settings.data_path)
    print(f"built dataset version {args.version}: {rows} rows -> data/telco_churn.csv")
    print("next: `dvc add data/telco_churn.csv` to record this version")


def cmd_sweep(settings, args) -> None:
    from .pipeline import sweep

    results = sweep(settings)
    header = ["run_id", "family", "C", "class_weight", "n_estimators", "max_depth",
              "roc_auc", "f1", "precision", "recall", "accuracy"]
    print(" | ".join(header))
    for row in results:
        print(" | ".join(str(row.get(key, "-")) for key in header))


def cmd_register(settings, args) -> None:
    from .registry import register

    result = register(settings)
    state = "already registered as" if result["already_registered"] else "registered as"
    print(result["reason"])
    print(f"run {result['run_id']} {state} {result['name']} version {result['version']}")
    print(f"alias @{result['alias']} -> version {result['version']}")


def cmd_runs_for_data(settings, args) -> None:
    from .tracking import mlflow_available, search_runs_by_data_version
    from .versioning import pointer_md5

    md5 = args.md5 or pointer_md5(settings.pointer_path)
    if not mlflow_available(settings):
        raise SystemExit(f"MLflow not reachable at {settings.mlflow_tracking_uri}")
    print(f"runs with tags.dvc_md5 = '{md5}':")
    frame = search_runs_by_data_version(settings, md5)
    if frame.empty:
        print("  (none)")
        return
    columns = [c for c in ["run_id", "tags.mlflow.runName", "tags.run_type", "params.family",
                           "metrics.roc_auc", "tags.git_commit"] if c in frame.columns]
    out = frame[columns].copy()
    if "tags.git_commit" in out.columns:
        out["tags.git_commit"] = out["tags.git_commit"].str[:8]
    print(out.to_string(index=False))


def cmd_chain(settings, args) -> None:
    from .registry import chain

    c = chain(settings)
    print(f"alias          : {c['alias']}")
    print(f"model version  : {c['version']}")
    print(f"run id         : {c['run_id']} ({c['run_name']})")
    print(f"params         : {json.dumps(c['params'], sort_keys=True)}")
    print(f"metrics        : {json.dumps(c['metrics'], sort_keys=True)}")
    print(f"git commit     : {c['git_commit']} (dirty={c['git_dirty']})")
    print(f"data md5       : {c['dvc_md5']}")
    print(f"remote URI     : {c['data_remote_uri']}")


def _require_prefect_server() -> str:
    """Refuse to run without the self-hosted server: an unset PREFECT_API_URL
    would start a temporary server and throw the run history away."""
    import os
    import urllib.request

    url = os.getenv("PREFECT_API_URL")
    if not url:
        raise SystemExit("PREFECT_API_URL is not set: copy it from .env.example into .env")
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=3):
            return url
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"No Prefect server at {url} ({exc}). Start it: "
                         "`docker compose up -d --wait`") from exc


def cmd_flow(settings, args) -> None:
    _require_prefect_server()
    from .flows import scheduled_run, training_flow
    from .orchestration import SCHEDULED_PARAMETERS

    try:
        if args.scheduled:
            print(f"running the deployment's entry point with {SCHEDULED_PARAMETERS}")
            verdict = scheduled_run()
        else:
            verdict = training_flow(pull=args.pull, push=args.push,
                                    register_model_version=args.register,
                                    require_committed_params=args.require_committed)
    except Exception as exc:  # noqa: BLE001 -- the flow run is already recorded as Failed
        sys.stdout.flush()
        print(f"FLOW FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("record: uv run python src/main.py runs --last 1", file=sys.stderr)
        sys.exit(1)
    print(f"flow finished: verdict {verdict.get('verdict')}")


def cmd_serve(settings, args) -> None:
    url = _require_prefect_server()
    from .flows import serve
    from .orchestration import DEPLOYMENT_NAME, SCHEDULED_PARAMETERS, TIMEZONE

    print(f"serving telco-churn-training/{DEPLOYMENT_NAME} on cron '{args.cron}' "
          f"({TIMEZONE}) with {SCHEDULED_PARAMETERS}")
    print(f"UI: {url.removesuffix('/api')} -- Ctrl-C stops the process and pauses the schedule")
    serve(args.cron)


def cmd_history(settings, args) -> None:
    _require_prefect_server()
    from .history import format_history, collect_history

    print(format_history(collect_history()))


def cmd_registry(settings, args) -> None:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(settings.mlflow_tracking_uri)
    name = settings.registered_model_name
    versions = sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
    alias = client.get_registered_model(name).aliases if versions else {}
    print(f"{name}: {len(versions)} version(s); aliases {alias}")
    for v in versions:
        print(f"  v{v.version}  run {v.run_id}  created {v.creation_timestamp}")


def cmd_runs(settings, args) -> None:
    from .orchestration import RECORD_PATH, format_record, read_records

    records = read_records(settings.project_root / RECORD_PATH)
    if not records:
        print(f"no records in {RECORD_PATH}")
    for record in records[-args.last:]:
        print(format_record(record))


# ── HW4: serving, rollout, monitoring ────────────────────────────────────────

def cmd_serve_api(settings, args) -> None:
    import uvicorn

    port = args.port or 5641
    print(f"serving on http://127.0.0.1:{port}  (docs at /docs)")
    uvicorn.run("mlops_project.api:app", host="127.0.0.1", port=port, workers=1)


def cmd_bake_info(settings, args) -> None:
    """KEY=value lines for `make image`; GATE_VERDICT counts only if it is for this run."""
    import shlex

    from .registry import publish_decision
    from .store import registry_version

    run_id = json.loads(settings.run_info_path.read_text(encoding="utf-8")).get("run_id") \
        if settings.run_info_path.exists() else None
    gate = json.loads(settings.gate_path.read_text(encoding="utf-8")) \
        if settings.gate_path.exists() else None
    allowed, reason = publish_decision(gate, run_id)
    verdict = (gate or {}).get("verdict", "none")
    if not allowed and verdict == "GO":
        verdict = "STALE"  # a GO, but recorded for another run than the model in models/
    values = {"RUN_ID": run_id or "none", "GATE_VERDICT": verdict, "GATE_REASON": reason,
              "CRITERIA_VERSION": (gate or {}).get("criteria_version", "none"),
              "MODEL_VERSION": registry_version(settings, run_id) or "none"}
    for key, value in values.items():
        print(f"{key}={shlex.quote(str(value))}")


def cmd_model_publish(settings, args) -> None:
    from .store import format_versions, list_versions, publish_version

    result = publish_version(settings, args.store_version or "v1", force=args.force)
    record = result["provenance"]
    print(f"published {result['version']} -> {result['path']}  "
          f"(run {record['run_id']}, gate {record['gate_verdict']}"
          f"{', FORCED' if record['forced'] else ''})")
    print(format_versions(list_versions(settings)))


def cmd_model_publish_variant(settings, args) -> None:
    from .store import format_versions, list_versions, publish_variant

    if not args.set:
        raise SystemExit("give at least one --set section.key=value, e.g. --set train.C=0.1")
    overrides = dict(item.split("=", 1) for item in args.set)
    code = publish_variant(settings, args.store_version or "v2", overrides, force=args.force)
    print(format_versions(list_versions(settings)))
    sys.exit(code)


def cmd_store_list(settings, args) -> None:
    from .store import format_versions, list_versions, store_dir

    print(f"  {store_dir(settings)}")
    print(format_versions(list_versions(settings)))


def cmd_release_check(settings, args) -> None:
    from .release import load_release, problems
    from .store import PROVENANCE_FILE, store_dir

    release = load_release()
    found = problems(release)
    if not found:
        for key in ("candidate", "replaces"):
            version = release["model"][key]
            record_path = store_dir(settings) / version / PROVENANCE_FILE
            if not record_path.exists():
                found.append(f"`model.{key}` {version} is not in the model store")
            elif json.loads(record_path.read_text(encoding="utf-8")).get("gate_verdict") != "GO":
                found.append(f"`model.{key}` {version} has no GO verdict in the store")
    if found:
        print("release.yaml is not ready:\n" + "\n".join(f"  - {p}" for p in found))
        sys.exit(1)
    print("release.yaml is complete.")


def cmd_release_value(settings, args) -> None:
    from .release import load_release, value

    print(value(load_release(), args.key))


def _quiet_in_process() -> None:
    """In-process runs print a report; the per-request JSON access log would bury it."""
    import logging
    import warnings

    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    logging.getLogger("telco.access").setLevel(logging.WARNING)


def cmd_smoke(settings, args) -> None:
    import os

    from .smoke import DEFAULT_MIN_SPREAD, format_smoke, run_smoke
    from .store import MODEL_FILE, store_dir

    if args.url:
        import httpx

        client = httpx.Client(base_url=args.url, timeout=15.0,
                              headers={"Host": args.host} if args.host else None)
        target = args.url + (f" (Host: {args.host})" if args.host else "")
    else:
        _quiet_in_process()
        from fastapi.testclient import TestClient

        from .api import create_app

        if args.store_version:
            model = store_dir(settings) / args.store_version / MODEL_FILE
            if not model.exists():
                raise SystemExit(f"{model} does not exist: `make store-list`")
            os.environ["MODEL_PATH"] = str(model)
        client = TestClient(create_app())
        _quiet_in_process()
        target = f"in-process app, MODEL_PATH={os.getenv('MODEL_PATH', '(working tree)')}"
    min_spread = args.min_spread if args.min_spread is not None else DEFAULT_MIN_SPREAD
    report = run_smoke(client, expect_version=args.store_version, min_spread=min_spread)
    print(format_smoke(report, target))
    if report["verdict"] != "PASS":
        sys.exit(1)


def cmd_split_measure(settings, args) -> None:
    from .loadtest import format_split, run_load, summarise

    result = run_load(args.url, host=args.host, requests=args.requests or 200, concurrency=1)
    print(format_split(summarise(result), declared=args.declared))


def cmd_loadtest(settings, args) -> None:
    from .loadtest import format_load, run_load, summarise

    levels = [int(c) for c in (args.concurrency_levels or "1,4,16").split(",")]
    rows = [summarise(run_load(args.url, host=args.host, requests=args.requests or 200,
                               concurrency=level)) for level in levels]
    print(f"  target {args.url}, {args.requests or 200} requests per level")
    print(format_load(rows, args.max_p95_ms, args.max_error_rate))


def cmd_traffic(settings, args) -> None:
    from pathlib import Path

    from .traffic import records_from_csv, send

    source = Path(getattr(args, "from") or "data/processed/test.csv")
    records = records_from_csv(source, args.limit)
    url = args.url or "http://127.0.0.1:5662"
    print(f"  sending {len(records)} records from {source} to {url}/predict "
          f"(~{args.rate}/s, a violation every {args.violations_every or 'never'}, "
          f"an unknown path every {args.unknown_every or 'never'})")
    statuses = send(url, records, rate=args.rate, violations_every=args.violations_every,
                    unknown_every=args.unknown_every)
    print(f"  statuses: {dict(sorted(statuses.items(), key=str))}")
    if statuses.get("unreachable"):
        sys.exit(1)


def cmd_metrics_show(settings, args) -> None:
    from fastapi.testclient import TestClient
    from prometheus_client import CollectorRegistry

    from .api import create_app
    from .metrics import render
    from .smoke import CLEAR_CHURNER, CLEAR_STAYER, FORBIDDEN

    _quiet_in_process()
    registry = CollectorRegistry()
    client = TestClient(create_app(registry))
    _quiet_in_process()
    client.get("/health")
    client.post("/predict", json=CLEAR_CHURNER)
    client.post("/predict", json=CLEAR_STAYER)
    client.post("/predict", json=FORBIDDEN)
    client.get("/customers/9300-AGZNL")
    client.get("/customers/4277-BWBML")
    print("  in-process: GET /health, 2 valid + 1 forbidden POST /predict, "
          "2 GETs to paths that do not exist")
    for line in render(registry).splitlines():
        if line.startswith(("http_requests_total", "model_")) or (
                line.startswith("http_request_duration_seconds_bucket") and "/predict" in line):
            print("   ", line)


def cmd_slo_budget(settings, args) -> None:
    from .slo import format_budget, load_slo

    print(format_budget(load_slo()))


def cmd_drift_report(settings, args) -> None:
    from pathlib import Path

    from .drift import build_report, format_report, load_policy, write_report

    root = settings.project_root
    report = build_report(load_policy(), root,
                          source=Path(args.log) if args.log else None,
                          html_path=root / "reports" / "drift.html")
    write_report(report, root / "reports" / "drift.json")
    print(format_report(report))
    print("\n  wrote reports/drift.json and reports/drift.html")


COMMANDS = {
    "validate": cmd_validate,
    "prepare": cmd_prepare,
    "train": cmd_train,
    "evaluate": cmd_evaluate,
    "gate": cmd_gate,
    "make-data": cmd_make_data,
    "sweep": cmd_sweep,
    "register": cmd_register,
    "baseline": cmd_baseline,
    "measure": cmd_measure,
    "demo-data-gate": cmd_demo_data_gate,
    "demo-model-gate": cmd_demo_model_gate,
    "runs-for-data": cmd_runs_for_data,
    "chain": cmd_chain,
    "flow": cmd_flow,
    "serve": cmd_serve,
    "history": cmd_history,
    "runs": cmd_runs,
    "registry": cmd_registry,
    "serve-api": cmd_serve_api,
    "bake-info": cmd_bake_info,
    "model-publish": cmd_model_publish,
    "model-publish-variant": cmd_model_publish_variant,
    "store-list": cmd_store_list,
    "release-check": cmd_release_check,
    "release-value": cmd_release_value,
    "smoke": cmd_smoke,
    "split-measure": cmd_split_measure,
    "loadtest": cmd_loadtest,
    "traffic": cmd_traffic,
    "metrics-show": cmd_metrics_show,
    "slo-budget": cmd_slo_budget,
    "drift-report": cmd_drift_report,
}


def _utf8_console() -> None:
    """MLflow prints emoji; a default Windows console (cp1252) crashes on them."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> None:
    _utf8_console()
    parser = argparse.ArgumentParser(prog="mlops-project", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--version", type=int, default=2, help="make-data: dataset version")
    parser.add_argument("--md5", help="runs-for-data: the data md5 (default: current pointer)")
    parser.add_argument("--pull", action="store_true", help="flow: dvc pull the data first")
    parser.add_argument("--push", action="store_true", help="flow: dvc push after a GO")
    parser.add_argument("--register", action="store_true",
                        help="flow: register + alias the model after a GO")
    parser.add_argument("--require-committed", action="store_true",
                        help="flow: refuse an uncommitted params.yaml")
    parser.add_argument("--scheduled", action="store_true",
                        help="flow: run with exactly the deployment's parameters")
    parser.add_argument("--cron", default="0 3 * * 1", help="serve: the cron schedule")
    parser.add_argument("--last", type=int, default=10, help="runs: how many records")
    # HW4
    parser.add_argument("--port", type=int, help="serve-api: port (default 5641)")
    parser.add_argument("--store-version", help="model-publish*/smoke: a store version, e.g. v2")
    parser.add_argument("--force", action="store_true",
                        help="model-publish*: publish a model without a GO")
    parser.add_argument("--set", action="append",
                        help="model-publish-variant: section.key=value in params.yaml")
    parser.add_argument("--key", help="release-value: a dotted key, e.g. canary.percent")
    parser.add_argument("--url", help="smoke/split-measure/loadtest/traffic: the endpoint")
    parser.add_argument("--host", help="smoke/split-measure/loadtest: a Host header")
    parser.add_argument("--min-spread", type=float,
                        help="smoke: smoke.min_probability_spread from release.yaml")
    parser.add_argument("--requests", type=int, help="split-measure/loadtest: requests")
    parser.add_argument("--declared", type=int, help="split-measure: the canary percentage")
    parser.add_argument("--concurrency-levels", help="loadtest: e.g. 1,4,16")
    parser.add_argument("--max-p95-ms", type=float, help="loadtest: load.max_p95_ms")
    parser.add_argument("--max-error-rate", type=float, help="loadtest: load.max_error_rate")
    parser.add_argument("--from", help="traffic: a CSV of records (default the test split)")
    parser.add_argument("--limit", type=int, help="traffic: send only the first N rows")
    parser.add_argument("--rate", type=float, default=50.0, help="traffic: requests/second")
    parser.add_argument("--violations-every", type=int, default=0,
                        help="traffic: every k-th record is one the contract rejects")
    parser.add_argument("--unknown-every", type=int, default=0,
                        help="traffic: a GET to an unknown path after every k-th record")
    parser.add_argument("--log", help="drift-report: a prediction log other than drift.yaml's")
    args = parser.parse_args(argv)
    from .pipeline import GateRefused
    from .registry import PublishRefused

    try:
        COMMANDS[args.command](load_settings(), args)
    except (GateRefused, PublishRefused) as refusal:
        # A refusal is an answer, not a crash: one clear line and a non-zero exit,
        # which is what makes `dvc repro` stop. Flush stdout first so the report
        # prints before the refusal line.
        sys.stdout.flush()
        print(f"REFUSED: {refusal}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
