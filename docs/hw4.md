# HW4: Serving, rollout and monitoring

The churn model is now served over HTTP (FastAPI), packaged in an image that only a GO can
build, published to a model store that only a GO can enter, released to 10% of requests on
KServe, and rolled back. The service exposes Prometheus metrics, has a written availability
SLO with an alert that I made fire, and its prediction log feeds an Evidently drift report.

Everything below was run on this machine (Windows 11, Docker Desktop, kind v0.32.0); the
outputs are pasted as they printed, shortened only where marked `[...]`.

| Path | What | Req. |
| --- | --- | --- |
| `src/mlops_project/api.py`, `contract.py` | the service; the request contract derived from the HW2 contract | R1 |
| `src/mlops_project/metrics.py` | the counter, the histogram, the middleware | R6 |
| `serve.Dockerfile`, `Makefile` (`make image`) | the serving image, built only after a GO | R2 |
| `src/mlops_project/store.py`, `release.yaml` | publishing to `model-store/` (GO only), the rollout plan | R3 |
| `src/mlops_project/smoke.py` | the smoke test | R4 |
| `k8s/` | kind cluster, store volume, `InferenceService` v1, its canary v2, Job template | R5 |
| `src/mlops_project/loadtest.py` | `split-measure` (and the optional load test), run as a Job in the cluster | R5 |
| `slo.yaml`, `compose.yaml`, `prometheus/` | the SLO, Prometheus + the API in Compose, the rules and their promtool tests | R7 |
| `drift.yaml`, `src/mlops_project/drift.py`, `reports/drift.json` | the drift report | R8 |
| `tests/test_api.py`, `test_metrics.py`, `test_smoke_suite.py`, `test_store.py`, `test_rollout_files.py`, `test_slo.py`, `test_drift.py` | the HW4 tests (51) | R1, R3–R8 |

None of the new modules is a dependency of a DVC stage, so adding them re-ran nothing:
`dvc status` still says `Data and pipelines are up to date.` and the committed HW2/HW3
outputs (gate GO, run `32a036e5`) are unchanged.

---

## Setup (fresh clone)

```bash
uv sync --locked --all-groups
uv run --frozen pytest -q              # Docker stopped, no cluster, no data: all pass
cp .env.example .env
set -a && . ./.env && set +a
docker compose up -d --wait            # postgres, s3, mlflow, prefect (+ prometheus, idle)

# data and model, as in docs/hw3.md: rebuild dataset v2 (same md5 3b0bfab2...), train, gate
uv run python src/main.py make-data --version 2
uv run dvc repro                       # ends in GATE GO; then restore the committed outputs:
git restore --staged --worktree -- params.yaml dvc.lock metrics models/run.json reports data/telco_churn.csv.dvc
uv run dvc checkout --force

make image                             # builds after a GO, refuses after a NO-GO (R2)
make model-publish VERSION=v1          # the model into model-store/v1 (R3)
make smoke-local VERSION=v1            # the in-process smoke test: PASS, exit 0 (R4)
```

On a fresh clone `dvc repro` trains a new run (the model is not in Git), so `make image` and
`make model-publish` use that run's id and its GO. `make model-publish` with the stack down
works too; only `model_version` (the registry version) is then `null`.

`make` needs GNU make and a POSIX shell (Git Bash on Windows). Every target is a thin wrapper
around `uv run python src/main.py <command>`, kubectl or docker.

---

## R1 — The prediction service

`POST /predict` takes one customer as the raw data has it (19 features, no `customerID`,
no `Churn`) and checks it in two layers before the model runs:

1. **Pydantic** (`PredictionRequest`): every field present, the right type, no extra field
   (`extra="forbid"` mirrors the contract's `strict=True`). Failures are FastAPI's own 422.
2. **Pandera**: `contract.PREDICTION_SCHEMA` is `ModelInputSchema.to_schema()` from HW2 with
   the label removed. It is *derived*, not copied, so serving and training check the same rules.
   `SeniorCitizen` is converted to `"0"/"1"` exactly as `data.clean` does it. A failure gets a
   422 that names every failed check and the column and value that failed it.

The request model lists the fields a second time, so
`test_the_request_model_lists_the_same_fields_as_the_contract` checks the two lists agree, and
`test_the_serving_contract_is_the_hw2_contract_without_the_label` checks the checks are the
HW2 ones.

`GET /health` is 503 while no model is loaded (Kubernetes then sends no traffic) and 200 with
the loaded model's store version, registry version, run id, gate verdict and criteria version.
They are read from the files next to the model (`provenance.json` in the store, `baked.json`
in the image), never from the registry: an alias can move after a release, this process can't.

```text
$ curl -s localhost:5642/health          # the image from R2, run alone (make run-image)
{"status":"ok","store_version":null,"model_version":"none","run_id":"32a036e50c5c4998ace834be8a9f312c","gate_verdict":"GO","criteria_version":"1.0.0","schema_version":"1.0.0","model_source":"baked into the image","model_path":"/app/models/model.joblib","revision":null}

$ curl -s -X POST localhost:5642/predict -H 'Content-Type: application/json' -d '{"gender":"Male","SeniorCitizen":1,"Partner":"No","Dependents":"No","tenure":1,"PhoneService":"Yes","MultipleLines":"Yes","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":94.0,"TotalCharges":94.0}'
{"prediction":1,"probability":0.9381,"store_version":null,"model_version":"none","revision":null,"schema_version":"1.0.0"}

$ curl -s -w '\n%{http_code}\n' -X POST localhost:5642/predict ... "tenure":-1 ...
{"detail":{"message":"the record failed the model-input contract","contract":"PredictionInput","schema_version":"1.0.0","failed_checks":["greater_than_or_equal_to(0)"],"failures":[{"column":"tenure","check":"greater_than_or_equal_to(0)","value":-1}]}}
422
```

(`model_version` printed `"none"` in that first build; the app now maps it to `null`.)

The tests (`tests/test_api.py`, 12) use FastAPI's `TestClient` over a model trained on the
synthetic Telco rows, so they pass with Docker stopped, no cluster and no dataset:

```text
tests/test_api.py::test_the_request_model_lists_the_same_fields_as_the_contract PASSED
tests/test_api.py::test_the_serving_contract_is_the_hw2_contract_without_the_label PASSED
tests/test_api.py::test_a_valid_record_is_scored PASSED
tests/test_api.py::test_an_impossible_value_gets_a_422_naming_the_failed_check PASSED
tests/test_api.py::test_every_failed_check_is_named_not_only_the_first PASSED
tests/test_api.py::test_an_extra_field_is_rejected PASSED
tests/test_api.py::test_a_missing_field_is_rejected PASSED
tests/test_api.py::test_a_wrong_type_is_rejected PASSED
tests/test_api.py::test_field_order_does_not_matter PASSED
tests/test_api.py::test_health_reports_version_run_and_gate_verdict PASSED
tests/test_api.py::test_health_is_503_until_a_model_is_loaded PASSED
tests/test_api.py::test_health_does_not_hide_a_refused_model PASSED
```

## R2 — A serving image

`serve.Dockerfile`: `python:3.12-slim`, uv, `uv sync --locked --no-dev` (no test or drift
group, so no Evidently in the image), the code, `models/model.joblib`, and `models/baked.json`
with the run id, verdict and criteria version passed in as build args (also OCI labels).
One uvicorn worker, because each worker would keep its own metric counters.

`make image` asks `src/main.py bake-info` for the verdict. It uses the same rule as
`register` (`registry.publish_decision`): a GO counts only if `reports/gate.json` was recorded
for the run in `models/run.json`. Otherwise the target refuses and says why.

After a GO:

```text
$ make image
model: run=32a036e50c5c4998ace834be8a9f312c gate=GO criteria=1.0.0 registry version=none
[...]
#18 naming to docker.io/library/telco-churn-api:local done
real    0m57.679s

$ docker inspect telco-churn-api:local --format '{{json .Config.Labels}}'
{"mlops.telco.criteria-version":"1.0.0","mlops.telco.gate-verdict":"GO","mlops.telco.model-version":"none","mlops.telco.run-id":"32a036e50c5c4998ace834be8a9f312c","org.opencontainers.image.title":"telco-churn-api"}
```

After a NO-GO (params changed to `C=0.0001, class_weight=none`, `dvc repro`, then restored):

```text
image before: sha256:c7e31b4b1b0bf66766530f841762cb7a9ccad53cdd2b5fb20f02e675667d27f0
$ dvc repro
GATE NO-GO (criteria 1.0.0): 2 passed, 12 failed, 1 SKIPPED
REFUSED: model gate: NO-GO
[dvc repro exit code 255]
$ make image
model: run=6513932001334abbaa13e1d6135200b0 gate=NO-GO criteria=1.0.0 registry version=none

REFUSING to build telco-churn-api:local: the recorded gate verdict is 'NO-GO' (gate verdict is NO-GO: floor.f1; floor.recall; regression.roc_auc; slice.contract.Month-to-month; slice.contract.One year; slice.gender.Female; slice.gender.Male; slice.senior_citizen.non_senior; slice.senior_citizen.senior; slice.tenure_band.0-12m; slice.tenure_band.13-48m; slice.tenure_band.49-72m).
An image is a release, and only a model with a GO for its own run may be released.
make: *** [Makefile:43: image] Error 1
[make image exit code 2]
=== restore the committed state (Git + DVC cache, no retraining) ===
image after:  sha256:c7e31b4b1b0bf66766530f841762cb7a9ccad53cdd2b5fb20f02e675667d27f0
```

## R3 — Model versions and a rollout plan

`make model-publish VERSION=vN` copies `models/model.joblib` to `model-store/vN/` with
`provenance.json` next to it: store version, run id, gate verdict and its reasons, criteria
version, the registry version made from that run (or `null`), the training params, the test
metrics, the data md5 and the commit. It refuses unless the gate recorded a GO **for this
run**; `FORCE=1` publishes anyway, records the real verdict and `"forced": true`.

`make model-publish-variant VERSION=vN SET="train.C=0.1"` changes `params.yaml`, runs the
real `dvc repro` (so the gate decides), publishes, and restores the committed state
(`git restore --staged --worktree` + `dvc checkout --force`, as in docs/hw3.md).

| store | model | run | gate | ROC-AUC | F1 | recall |
| --- | --- | --- | --- | --- | --- | --- |
| v1 | logreg C=1.0, balanced (the pipeline's model) | `32a036e5` | GO | 0.8461 | 0.6284 | 0.7966 |
| v2 | logreg C=0.1, balanced | `70df26c7` | GO | 0.8454 | 0.6316 | 0.7966 |
| v3 | logreg C=0.0001, no class weights (the bad model) | `272d0457` | NO-GO, forced | 0.8336 | 0.0 | 0.0 |

I also tried random forests for v2 (`n_estimators=200, max_depth=8` and `300/6`, balanced):
both NO-GO, `slice.contract.One year` below F1 0.20, so the gate kept them out.

```text
$ make model-publish VERSION=v1
published v1 -> C:\...\mlops-project\model-store\v1  (run 32a036e50c5c4998ace834be8a9f312c, gate GO)

$ make model-publish-variant VERSION=v2 SET="train.C=0.1"
params.yaml: {'train.C': '0.1'}
[...]
GATE GO (criteria 1.0.0): 14 passed, 0 failed, 1 SKIPPED
  PASS     regression.roc_auc   observed=0.8454, baseline=0.8461, delta=-0.0007, threshold=0.01
[...]
[dvc repro exit code 0: GO]
published v2 -> C:\...\mlops-project\model-store\v2
=== restore the committed state (Git + DVC cache, no retraining) ===

$ make model-publish-variant VERSION=v3 SET="train.C=0.0001 train.class_weight=none"
[...]
GATE NO-GO (criteria 1.0.0): 2 passed, 12 failed, 1 SKIPPED
[dvc repro exit code 255: stopped (NO-GO?)]
REFUSING to publish v3: gate verdict is NO-GO: floor.f1; floor.recall; regression.roc_auc; slice.contract.Month-to-month; [...]. Only a model with a GO for its own run may be published; --force (make ... FORCE=1) publishes it anyway.
=== restore the committed state (Git + DVC cache, no retraining) ===
$ ls model-store
v1  v2

$ make model-publish-variant VERSION=v3 SET="train.C=0.0001 train.class_weight=none" FORCE=1
[...]
published v3 -> C:\...\mlops-project\model-store\v3  (FORCED)

$ make store-list
  version  model                              gate   roc_auc  recall  file  run
  -----------------------------------------------------------------------------------------
  v1       logreg C=1.0 cw=balanced           GO     0.8461   0.7966  yes   32a036e50c5c4998ace834be8a9f312c
  v2       logreg C=0.1 cw=balanced           GO     0.8454   0.7966  yes   70df26c72b5d4798830eb57d82e51162
  v3       logreg C=0.0001 cw=none            NO-GO* 0.8336   0.0     yes   272d045797054b54848ba1bb4206628b
  * published with --force

$ cat model-store/v3/provenance.json        # [...] = the 12 reasons
{ "criteria_version": "1.0.0", "data_md5": "3b0bfab28a8101b4e4fdd08025a5c235", "forced": true,
  "gate_reasons": ["floor.f1", "floor.recall", "regression.roc_auc", [...]],
  "gate_verdict": "NO-GO", "git_commit": "3a725ae", "metrics": {"recall": 0.0, "roc_auc": 0.8336, [...]},
  "model_version": null, "run_id": "272d045797054b54848ba1bb4206628b", "store_version": "v3", [...] }
```

`tests/test_store.py` (8 tests) checks the refusal without Docker: a NO-GO is refused and
nothing is written, a GO recorded for another run is refused, a missing verdict is refused,
`force` records the real verdict.

**The rollout plan** is [`release.yaml`](../release.yaml), with Lab 10's keys: candidate v2
replaces v1, canary at 10%, `smoke.min_probability_spread` 0.5, load estimates (5 req/s,
p95 ≤ 250 ms, error rate ≤ 1%), and the promote and rollback conditions. The Makefile reads
`canary.percent` and the spread from it, and `make release-check` checks it is complete and
that both versions are in the store with a GO:

```text
$ make release-check
release.yaml is complete.
```

## R4 — A smoke test that fails a bad model

`src/mlops_project/smoke.py`, 3 groups, 7 checks, all always run:

| check | passes when |
| --- | --- |
| `identity.health` | `/health` is 200 with `status: ok` |
| `identity.version` | it serves the store version the release expects |
| `identity.gate` | its recorded gate verdict is GO |
| `contract.forbidden_rejected` | `tenure: -1` gets a 422 naming `greater_than_or_equal_to(0)` |
| `behaviour.churner_predicted_churn` | customer 9300-AGZNL is predicted to churn |
| `behaviour.stayer_predicted_stay` | customer 4277-BWBML is predicted to stay |
| `behaviour.not_flat` | their probabilities are at least `smoke.min_probability_spread` (0.5) apart |

It runs in-process against a store version (`make smoke-local VERSION=vN`: `TestClient` with
`MODEL_PATH=model-store/vN/model.joblib`) and against a deployed endpoint (`make smoke`: a Job
in the cluster with `httpx` against the newest revision's own address, see R5). It exits 1 if
any check fails, and `make canary-shift` stops on that.

**The behaviour records** are two real customers from the two ends of the data, the rows
every model the project has trained scores most and least likely to churn:

- **9300-AGZNL** (row 4802, *churned*): a senior, no partner, no dependents, one month in, on
  month-to-month, fiber with streaming but no security, backup, protection or support, paying
  94.00 by electronic check, paperless.
- **4277-BWBML** (row 2340, *stayed*): 72 months (the maximum), a two-year contract, phone only
  at 19.95, automatic bank transfer, partner and dependents.

Their answers should not change between good models because each one sits on the same side of
*every* strong signal the data has. Contract type, tenure, internet type, payment method and
the missing support add-ons are the features with the largest churn-rate differences
(month-to-month 43% vs two-year 3%; tenure 0–12 m 47% vs 49–72 m 8%), and all of them point
the same way for each customer. A model that passes the gate (ROC-AUC ≥ 0.836, recall ≥ 0.70,
every scored slice ≥ F1 0.20) cannot invert that ordering. Measured: v1 0.9381 / 0.0056,
v2 0.9385 / 0.0087, and a balanced random forest (200 trees, depth 8) 0.928 / 0.008. A retrain or a different family
moves the probabilities by hundredths, far from the 0.5 threshold. If one of these answers
flips, the model is broken (wrong file, a flat model, a feature encoded differently), not
merely different.

```text
$ make smoke-local VERSION=v1
  smoke test against in-process app, MODEL_PATH=C:\...\model-store\v1\model.joblib
    pass  identity.health                    status=ok source=MODEL_PATH=C:\...\model-store\v1\model.joblib revision=-
    pass  identity.version                   expected v1, serving v1 (run 32a036e50c5c4998ace834be8a9f312c)
    pass  identity.gate                      gate_verdict=GO (a release needs GO)
    pass  contract.forbidden_rejected        422 naming ['greater_than_or_equal_to(0)']
    pass  behaviour.churner_predicted_churn  9300-AGZNL p=0.9381 -> 1
    pass  behaviour.stayer_predicted_stay    4277-BWBML p=0.0056 -> 0
    pass  behaviour.not_flat                 probability spread 0.9325 (minimum 0.5)
  PASS: 7 passed, 0 failed

$ make smoke-local VERSION=v2
    [...]
    pass  behaviour.churner_predicted_churn  9300-AGZNL p=0.9385 -> 1
    pass  behaviour.stayer_predicted_stay    4277-BWBML p=0.0087 -> 0
    pass  behaviour.not_flat                 probability spread 0.9298 (minimum 0.5)
  PASS: 7 passed, 0 failed

$ make smoke-local VERSION=v3; echo $?
  smoke test against in-process app, MODEL_PATH=C:\...\model-store\v3\model.joblib
    pass  identity.health                    status=ok source=MODEL_PATH=C:\...\model-store\v3\model.joblib revision=-
    pass  identity.version                   expected v3, serving v3 (run 272d045797054b54848ba1bb4206628b)
    FAIL  identity.gate                      gate_verdict=NO-GO (a release needs GO)
    pass  contract.forbidden_rejected        422 naming ['greater_than_or_equal_to(0)']
    FAIL  behaviour.churner_predicted_churn  9300-AGZNL p=0.3462 -> 0
    pass  behaviour.stayer_predicted_stay    4277-BWBML p=0.1904 -> 0
    FAIL  behaviour.not_flat                 probability spread 0.1558 (minimum 0.5)
  FAIL: 4 passed, 3 failed (identity.gate, behaviour.churner_predicted_churn, behaviour.not_flat)
make: *** [Makefile:82: smoke-local] Error 1
2
```

The bad model loads, answers `/health` with 200 and every prediction with 200; a readiness
probe would send it traffic. Only the smoke test notices. Even without its recorded verdict
(`identity.gate`), the behaviour checks catch it.

**The test** (`tests/test_smoke_suite.py`) runs this without Docker or data. `conftest.py`
trains the same two configurations (`C=1.0, balanced` and `C=0.0001, none`) on synthetic Telco
rows and asks the **real** gate (`gates.evaluate_gate` with the committed `params.yaml`
acceptance criteria and `metrics/baseline.json`) for each verdict: the bad one is refused
(`floor.f1`, `floor.recall`). Then it asserts the smoke test fails it with exactly
`identity.gate`, `behaviour.churner_predicted_churn` and `behaviour.not_flat`, passes the good
one, and that `src/main.py smoke` exits 1 on the bad model and 0 on the good one.

```text
tests/test_smoke_suite.py::test_the_refused_model_is_refused_by_the_gate PASSED
tests/test_smoke_suite.py::test_the_refused_model_looks_healthy_to_kubernetes PASSED
tests/test_smoke_suite.py::test_the_smoke_test_fails_the_refused_model_and_names_the_checks PASSED
tests/test_smoke_suite.py::test_the_smoke_test_passes_the_good_model PASSED
tests/test_smoke_suite.py::test_the_smoke_test_catches_the_wrong_version PASSED
tests/test_smoke_suite.py::test_the_smoke_command_exits_non_zero_on_the_refused_model PASSED
tests/test_smoke_suite.py::test_the_smoke_command_exits_zero_on_the_good_model PASSED
```

## R5 — A canary and a rollback

A kind cluster `telco` (one node, `k8s/kind-cluster.yaml`) with Lab 10's installer: KServe
v0.20.0 in Knative mode, Istio 1.27.1, Knative 1.21.1, cert-manager. The model store is the
host folder `model-store/`, mounted into the node at `/var/lib/model-store` and offered to
KServe as the PVC `telco-models` (`k8s/model-store.yaml`), so `storageUri: pvc://telco-models/v2`
is store version v2. The gateway listens on `127.0.0.1:5650`.

```bash
make kind-up            # the cluster
make kserve-install     # cert-manager, Istio, Knative, KServe (~6 min)
```

Two changes to Lab 10's way of installing, both in the `kserve-install` target:

- The installer checks the OS and stops on Windows (`Unsupported OS MINGW64`). It now runs
  unchanged (SHA-256 checked against `KSERVE_SHA256`) in a Linux container (`alpine/k8s`) on
  kind's Docker network, with the cluster's internal kubeconfig in `.kserve/` (git-ignored).
- Istio's Helm repository on `storage.googleapis.com` answers **403**, so the copy that runs takes
  the same three charts at the same version from Istio's OCI registry. `sed` changes three
  lines, and the target prints the `diff`:

```text
Pulled: gcr.io/istio-release/charts/base:1.27.1
Pulled: gcr.io/istio-release/charts/istiod:1.27.1
Pulled: gcr.io/istio-release/charts/gateway:1.27.1
[SUCCESS] Successfully installed Istio 1.27.1 via Helm
[SUCCESS] Istio is ready!
[SUCCESS] Successfully installed Knative Operator v1.21.1
[SUCCESS] Knative Operator and Serving are ready!
[SUCCESS] KServe CRD and core components installed successfully!
[SUCCESS] KServe is ready!
exit 0
```

The `InferenceService` runs **our** image (`telco-churn-api:local`, the R2 image, loaded with
`kind load`) as a custom predictor container named `kserve-container`. KServe's storage
initializer copies `STORAGE_URI` (a store version) to `/mnt/models`, and the app loads
`MODEL_PATH=/mnt/models/model.joblib` and its `provenance.json`. So `/health` and every answer
name the store version, run and revision that produced them. `enable-tag-routing` gives each
revision its own address (`latest-…`, `prev-…`). That is how the smoke test reaches the
canary while it gets 0% of the traffic.

The in-cluster checks (`make smoke`, `make split-measure`, `make loadtest`) run
`src/main.py` from the same image as a Job (`k8s/job.yaml`, no Istio sidecar), so their requests
take the same route as real traffic.

### 1. The first version

```text
$ make isvc-deploy
kind load docker-image telco-churn-api:local --name telco
Image: "telco-churn-api:local" with ID "sha256:5ee80aeccbf14ac0abbc059c8aa9c63eb30c16642372389383720e9d6ad780c4" not yet present on node "telco-control-plane", loading...
kubectl --context kind-telco apply -f k8s/model-store.yaml
persistentvolume/telco-models created
persistentvolumeclaim/telco-models created
kubectl --context kind-telco apply -f k8s/inferenceservice.yaml
inferenceservice.serving.kserve.io/telco-churn created
kubectl --context kind-telco wait --for=condition=Ready inferenceservice/telco-churn --timeout=300s
inferenceservice.serving.kserve.io/telco-churn condition met
  external: http://telco-churn.default.example.com
  internal: http://telco-churn.default.svc.cluster.local
  from the laptop: curl -s -H 'Host: telco-churn.default.example.com' http://127.0.0.1:5650/health

$ make isvc-health
{"status":"ok","store_version":"v1","model_version":null,"run_id":"32a036e50c5c4998ace834be8a9f312c","gate_verdict":"GO","criteria_version":"1.0.0","schema_version":"1.0.0","model_source":"MODEL_PATH=/mnt/models/model.joblib","model_path":"/mnt/models/model.joblib","revision":"telco-churn-predictor-00001"}

$ curl -s -H 'Host: telco-churn.default.example.com' -H 'Content-Type: application/json' -d @request.json http://127.0.0.1:5650/predict
{"prediction":0,"probability":0.3455,"store_version":"v1","model_version":null,"revision":"telco-churn-predictor-00001","schema_version":"1.0.0"}
```

(`model_version` is `null` because run `32a036e5` is not registered: the registry's two
versions come from HW2's runs. The store version and run id identify the model.)

### 2. The canary at 0%, the smoke test, then 10%

`make isvc-canary` applies `k8s/inferenceservice-canary.yaml` with `release.yaml`'s
`model.candidate` (v2) at `canaryTrafficPercent: 0`. `make canary-shift` runs the smoke test
as a Job against the new revision's own address `latest-telco-churn-predictor`, and only if it
passes does it set `release.yaml`'s `canary.percent` (10).

```text
$ make isvc-canary
sed -e "s|pvc://telco-models/v[0-9]*|pvc://telco-models/$(uv run --frozen --quiet python src/main.py release-value --key model.candidate)|" \
    -e 's|canaryTrafficPercent: *[0-9]*|canaryTrafficPercent: 0|' \
    k8s/inferenceservice-canary.yaml | kubectl --context kind-telco apply -f -
inferenceservice.serving.kserve.io/telco-churn configured
kubectl --context kind-telco wait --for=condition=Ready inferenceservice/telco-churn --timeout=300s
inferenceservice.serving.kserve.io/telco-churn condition met
NAME          URL                                      READY   PREV   LATEST   PREVROLLEDOUTREVISION         LATESTREADYREVISION           AGE
telco-churn   http://telco-churn.default.example.com   True    100    0        telco-churn-predictor-00001   telco-churn-predictor-00002   33s

NAME                          CONFIG NAME             GENERATION   READY   REASON   ACTUAL REPLICAS   DESIRED REPLICAS
telco-churn-predictor-00001   telco-churn-predictor   1            True             1                 1
telco-churn-predictor-00002   telco-churn-predictor   2            True             1                 1

  traffic split:
    telco-churn-predictor-00002 0%	tag=latest
    telco-churn-predictor-00001 100%	tag=prev

$ make canary-shift
  smoke test against http://latest-telco-churn-predictor.default.svc.cluster.local
    pass  identity.health                    status=ok source=MODEL_PATH=/mnt/models/model.joblib revision=telco-churn-predictor-00002
    pass  identity.version                   expected v2, serving v2 (run 70df26c72b5d4798830eb57d82e51162)
    pass  identity.gate                      gate_verdict=GO (a release needs GO)
    pass  contract.forbidden_rejected        422 naming ['greater_than_or_equal_to(0)']
    pass  behaviour.churner_predicted_churn  9300-AGZNL p=0.9385 -> 1
    pass  behaviour.stayer_predicted_stay    4277-BWBML p=0.0087 -> 0
    pass  behaviour.not_flat                 probability spread 0.9298 (minimum 0.5)
  PASS: 7 passed, 0 failed
kubectl --context kind-telco patch isvc telco-churn --type merge \
  -p "{\"spec\": {\"predictor\": {\"canaryTrafficPercent\": $(uv run --frozen --quiet python src/main.py release-value --key canary.percent)}}}"
inferenceservice.serving.kserve.io/telco-churn patched
NAME          URL                                      READY   PREV   LATEST   PREVROLLEDOUTREVISION         LATESTREADYREVISION           AGE
telco-churn   http://telco-churn.default.example.com   True    90     10       telco-churn-predictor-00001   telco-churn-predictor-00002   53s
[...]
  traffic split:
    telco-churn-predictor-00002 10%	tag=latest
    telco-churn-predictor-00001 90%	tag=prev
```

### 3. The split, counted from inside the cluster

`split-measure` sends N records from a Job to the service's internal address. It counts
which store version and revision answered each one, as the response body reports them:

```text
$ make split-measure N=400
  400 requests sent from inside the cluster, 400 answered 200; by store version / revision:
    v1 / telco-churn-predictor-00001                       360   90.0%
    v2 / telco-churn-predictor-00002                        40   10.0%
  declared canary percentage: 10%  (1 standard error at n=400: +/-1.5 points)
```

**400 requests, 40 answered by v2 (10.0%) against a declared 10%.** With a binomial standard
error of 1.5 points, anything from about 7% to 13% would have matched too.

Optional load test (`release.yaml`: 5 req/s expected, p95 ≤ 250 ms, error rate ≤ 1%), with the
same 90/10 split:

```text
$ make loadtest
  target http://telco-churn-predictor.default.svc.cluster.local, 200 requests per level
  conc  reqs      rps errors   p50 ms   p95 ms   p99 ms
     1   200     49.4      0    19.45    22.88    28.11  within
     4   200     42.0      0    81.71   206.32   273.71  within
    16   200     41.0      0   255.49  1170.54  1433.78  OVER
  release.yaml: p95 <= 250.0 ms, error rate <= 0.01
```

A pod limited to one CPU saturates at about 41–50 req/s, eight times the expected 5 req/s.
At concurrency 4 the p95 (206 ms) is still within the plan, and no request failed at any level.
At 16 concurrent requests the queue alone pushes p95 past 1 s. If the campaign tool ever sends
that many requests at once, the fix is `maxReplicas`/autoscaling, not a different model.

### 4. The rollback, timed

```text
$ time make rollback   (then poll until the split reports 100% to revision 00001)
kubectl --context kind-telco patch isvc telco-churn --type merge \
  -p '{"spec": {"predictor": {"canaryTrafficPercent": 0}}}'
inferenceservice.serving.kserve.io/telco-churn patched
  patch accepted after 0.3 s; status shows 00001 at 100% after 1.2 s

$ make isvc-status
NAME          URL                                      READY   PREV   LATEST   PREVROLLEDOUTREVISION         LATESTREADYREVISION           AGE
telco-churn   http://telco-churn.default.example.com   True    100    0        telco-churn-predictor-00001   telco-churn-predictor-00002   2m24s
[...]
  traffic split:
    telco-churn-predictor-00002 0%	tag=latest
    telco-churn-predictor-00001 100%	tag=prev

$ make isvc-health
{"status":"ok","store_version":"v1","model_version":null,"run_id":"32a036e50c5c4998ace834be8a9f312c","gate_verdict":"GO",[...],"revision":"telco-churn-predictor-00001"}

$ make split-measure N=400 DECLARED=0
  400 requests sent from inside the cluster, 400 answered 200; by store version / revision:
    v1 / telco-churn-predictor-00001                       400  100.0%
  declared canary percentage: 0%  (1 standard error at n=400: +/-0.0 points)
```

**The command took 0.3 s. The split showed v1 at 100% after 1.2 s, and v1 answered 400 of 400
requests counted in the cluster** (22 s from the command to the end of the count). The rollback
is fast because the v1 pod never stopped: only the route changes.

### 5. What the rollback did not put back

| | state after `make rollback` | what to do |
| --- | --- | --- |
| **The `InferenceService` spec** | still names v2: `STORAGE_URI=pvc://telco-models/v2`, `canaryTrafficPercent: 0`. The *latest* revision is v2. `make promote-canary`, or anyone removing the field, sends 100% to v2 again, and the v2 pod keeps running and using memory. | `make rollback-reapply` (below) |
| **The answers v2 already gave** | 40 customers in the count above (plus the smoke test's) got v2's score, and a CRM may already have acted on them. Nothing recalls them. The cluster has no prediction log, and v2's pod logs went when Knative scaled revision 00002 to zero (`No resources found`). Only the callers know which customers got a v2 answer. | the response names `store_version` and `revision`, so callers can store them; a cluster prediction log would be the next step |
| **The registry alias** | unchanged and never involved: `aliases {'staging': '2'}`, registry version 2 is HW2's run `7605f686`. Serving reads the store, not the registry, so the alias neither moved on the canary nor came back on the rollback. | nothing to undo, but it does not say what serves |
| **`metrics/baseline.json`** | unchanged (last commit `33f00fc`, HW2: ROC-AUC 0.8461 from `@staging`). The canary did not touch it. Had v2 been promoted and the baseline refreshed, the rollback would *not* revert that file, and the next gate would compare against v2. | `git restore metrics/baseline.json` if it was refreshed |
| **DVC files** | unchanged: `dvc status` → `Data and pipelines are up to date.`, no diff in `dvc.lock`, `data/*.dvc`, `metrics/`. The workspace still describes v1's training run. v2 lives only in `model-store/v2`, which the rollback leaves in place. | nothing; keep v2 in the store for the record |
| **`release.yaml`** | still says `candidate: v2`. The next `make isvc-canary` would deploy v2 again. | edit `model.candidate` before the next release |

```text
$ uv run python src/main.py registry
telco-churn-classifier: 2 version(s); aliases {'staging': '2'}
  v1  run 81b8aea3949949a7b48936eeafc5f0fb  created 1795459109546
  v2  run 7605f686037944c1ab6c8df07dd85e2b  created 1795459173639

$ uv run dvc status
Data and pipelines are up to date.

$ git status --short -- dvc.lock data/*.dvc metrics/
(no output: unchanged)

$ kubectl get pods -l serving.knative.dev/revision=telco-churn-predictor-00002
No resources found in default namespace.
```

**Putting the spec back: a second finding.** My first `rollback-reapply` simply applied
`k8s/inferenceservice.yaml`. Without `canaryTrafficPercent`, KServe routes 100% to the latest
*ready* revision, and for the ~8 s before the new v1 revision was up, that was **v2**:

```text
$ make rollback-reapply          # the first, unsafe version: kubectl apply -f k8s/inferenceservice.yaml
[...]
  traffic split:
    telco-churn-predictor-00002 100%	tag=latest
inferenceservice.serving.kserve.io/telco-churn condition met
  ready after 8 s
```

So the second step of a rollback briefly undid the first. `make rollback-reapply` now applies
the base manifest at `canaryTrafficPercent: 0`, so the old revision keeps all the traffic. It
smoke-tests the new v1 revision at its own address and only then removes the field. Repeated
with the traffic split polled every 0.5 s during the re-apply (v2 = revision 00004, v1 = 00003
and the new 00005):

```text
$ make rollback-reapply
sed -e 's|^\(    minReplicas:\)|    canaryTrafficPercent: 0\n\1|' k8s/inferenceservice.yaml | kubectl --context kind-telco apply -f -
inferenceservice.serving.kserve.io/telco-churn configured
kubectl --context kind-telco wait --for=condition=Ready inferenceservice/telco-churn --timeout=300s
inferenceservice.serving.kserve.io/telco-churn condition met
  smoke test against http://latest-telco-churn-predictor.default.svc.cluster.local
    pass  identity.health                    status=ok source=MODEL_PATH=/mnt/models/model.joblib revision=telco-churn-predictor-00005
    pass  identity.version                   expected v1, serving v1 (run 32a036e50c5c4998ace834be8a9f312c)
    [...]
  PASS: 7 passed, 0 failed
kubectl --context kind-telco patch isvc telco-churn --type json \
  -p '[{"op": "remove", "path": "/spec/predictor/canaryTrafficPercent"}]'
inferenceservice.serving.kserve.io/telco-churn patched
[...]
  traffic split:
    telco-churn-predictor-00005 100%	tag=latest
  done after 23 s

  distinct traffic splits seen during the re-apply:
      8  telco-churn-predictor-00004=0 telco-churn-predictor-00003=100
     18  telco-churn-predictor-00005=0 telco-churn-predictor-00003=100
     11  telco-churn-predictor-00005=100

$ make isvc-health
{"status":"ok","store_version":"v1",[...],"revision":"telco-churn-predictor-00005"}
```

v2 never got traffic during it. The same target also undoes a **promotion**: after
`make promote-canary` (v2 at 100%, `split-measure`: 200 of 200 by v2), `make rollback-reapply`
took 24 s and ended with v1 (revision 00007) at 100%, smoke test PASS.

---

## R6 — Request metrics

`src/mlops_project/metrics.py`: an ASGI middleware around the app, and `GET /metrics` in the
Prometheus text format (`prometheus_client`).

| metric | type | labels |
| --- | --- | --- |
| `http_requests_total` | counter | `method`, `route`, `status` |
| `http_request_duration_seconds` | histogram | `method`, `route` |
| `http_requests_in_flight` | gauge | – |
| `model_predictions_total` | counter | `outcome` |
| `model_churn_probability` | histogram (tenths) | – |
| `model_contract_violations_total` | counter | `check` |
| `model_info` | gauge, always 1 | `store_version`, `run_id`, `gate_verdict`, `schema_version` |

**Every label value comes from a list I can write down:**

- `method`: the HTTP methods.
- `route`: the route *template* the request matched (`/predict`, `/health`). A request that
  matched no route gets the single value `__unmatched__`, never the raw path.
- `status`: the status codes the app returns (200, 404, 422, 500, 503).
- `outcome`: `churn` or `stay`.
- `check`: the names of the contract's checks, a fixed set from `contract.py`.
- `model_info`'s values: one series per loaded model.

Anything unbounded (the path, a request id, the customer's values) goes into the JSON access
log instead. `/metrics` does not count itself.

**Buckets** `0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1, 2.5` s, chosen from
measurements. `/predict` takes 20–50 ms (mostly the Pandera check, then a one-row
`predict_proba`) and `/health` and 404s under 2 ms. So the bounds are dense from 10 to 150 ms,
where p50 and p95 fall, with one bound at 5 ms for the cheap routes. 0.25 s is `release.yaml`'s
`max_p95_ms`, so "the share of requests under the plan's limit" is exact, not interpolated.
0.5–2.5 s catch a throttled or cold pod. The run below confirms it: 1306 of 1761 under 20 ms,
1754 under 30 ms.

**The test** (`tests/test_metrics.py`, 8 tests, no server): `TestClient` sends `GET
/customers/9300-AGZNL` and `GET /wp-admin/setup.php`, then reads the registry. There is exactly one
`http_requests_total` series with `status="404"`, its `route` is `__unmatched__` and its value
is 2. Neither raw path appears anywhere in `/metrics`.

```text
tests/test_metrics.py::test_two_paths_that_do_not_exist_give_one_series PASSED
tests/test_metrics.py::test_the_raw_path_is_never_a_label_value PASSED
tests/test_metrics.py::test_requests_are_counted_by_method_route_template_and_status PASSED
tests/test_metrics.py::test_latency_is_observed_in_the_chosen_buckets PASSED
tests/test_metrics.py::test_the_buckets_are_sorted_and_include_the_release_plans_latency_limit PASSED
tests/test_metrics.py::test_the_metrics_endpoint_does_not_count_itself PASSED
tests/test_metrics.py::test_a_contract_violation_is_counted_by_check_name PASSED
tests/test_metrics.py::test_model_info_names_the_loaded_model PASSED
```

Against the running service in Compose: the 1761 test-split customers, every 20th made invalid
(`tenure -1`), and after every 50th a GET to `/customers/<i>`, **35 different paths that do not
exist**:

```text
$ make api-up
$ make traffic RATE=25 VIOLATIONS=20 UNKNOWN=50
  sending 1761 records from data\processed\test.csv to http://127.0.0.1:5662/predict (~25.0/s, a violation every 20, an unknown path every 50)
  statuses: {200: 1673, 404: 35, 422: 88}

$ make metrics-show
http_requests_total{method="GET",route="/health",status="200"} 14.0
http_requests_total{method="POST",route="/predict",status="200"} 1673.0
http_requests_total{method="POST",route="/predict",status="422"} 88.0
http_requests_total{method="GET",route="__unmatched__",status="404"} 35.0
http_request_duration_seconds_bucket{le="0.005",method="POST",route="/predict"} 0.0
http_request_duration_seconds_bucket{le="0.01",method="POST",route="/predict"} 0.0
http_request_duration_seconds_bucket{le="0.02",method="POST",route="/predict"} 1306.0
http_request_duration_seconds_bucket{le="0.03",method="POST",route="/predict"} 1754.0
http_request_duration_seconds_bucket{le="0.05",method="POST",route="/predict"} 1758.0
http_request_duration_seconds_bucket{le="0.075",method="POST",route="/predict"} 1759.0
http_request_duration_seconds_bucket{le="0.1",method="POST",route="/predict"} 1760.0
http_request_duration_seconds_bucket{le="0.15",method="POST",route="/predict"} 1761.0
[...]
http_request_duration_seconds_bucket{le="+Inf",method="POST",route="/predict"} 1761.0
http_request_duration_seconds_count{method="POST",route="/predict"} 1761.0
http_request_duration_seconds_sum{method="POST",route="/predict"} 34.37278990001141
model_predictions_total{outcome="stay"} 995.0
model_predictions_total{outcome="churn"} 678.0
model_contract_violations_total{check="greater_than_or_equal_to(0)"} 88.0
model_info{gate_verdict="GO",run_id="32a036e50c5c4998ace834be8a9f312c",schema_version="1.0.0",store_version="none"} 1.0
```

And in Prometheus (PromQL through its API):

```text
query: sum by (route, status) (http_requests_total{job="telco-churn-api"})
   {'route': '/health', 'status': '200'} 14
   {'route': '/predict', 'status': '200'} 1673
   {'route': '/predict', 'status': '422'} 88
   {'route': '__unmatched__', 'status': '404'} 35
query: histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{job="telco-churn-api",route="/predict"}[5m])))
   {} 0.028145348837209302
query: count(http_requests_total{job="telco-churn-api"})
   {} 4
```

35 different unknown paths are one series, and the counter has 4 series in all. The p95 of
`/predict` is 28 ms, well under the plan's 250 ms. (`store_version="none"`: the Compose
service runs the model baked into the image, not a store version.)

---

## R7 — An SLO and one alert

[`slo.yaml`](../slo.yaml):

- **SLI** = good / valid requests on `POST /predict`. Valid means the status is not 4xx
  (`status !~ "4.."`); good means a 2xx.
- **Target** 99.5%, **window** 30 days.
- **A 422 is not a valid request:** the contract rejected the caller's record, which is the
  service working as designed. If it counted, a client sending bad data could burn our budget,
  and a flood of 422s would hide real 5xx errors in a bigger denominator.
- A 503 (no model loaded) and a 500 are valid and bad.

**Error budget:**

(1 − 0.995) × 30 d × 1440 min/d = 0.005 × 43,200 min = **216 min (3 h 36 min) a month**.

```text
$ make slo-budget
  availability of /predict: target 99.500% over 30 days
    valid: requests to /predict that did not end in a 4xx (status !~ "4..")
    good : valid requests answered with a 2xx (status =~ "2..")
  error budget = (1 - 0.995) x 30 d x 1440 min/d = 0.0050 x 43,200 min = 216 min (3 h 36 min)
  burn-rate alert fast: 14.4x over 1h and 5m -> error ratio > 0.072 (page)
```

99.5% rather than 99.9% because there is one replica on one node, so every restart or release
already costs minutes. The CRM can show a customer without a score, so a few hours a month
without scores costs little. 99.9% (43 min) would leave no room for releases.

**Prometheus in Compose:** `compose.yaml` service `prometheus` (`prom/prometheus:v3.13.2`, UI on
`127.0.0.1:5660`). [`prometheus/prometheus.yml`](../prometheus/prometheus.yml) scrapes the API
by its Compose service name, `api:8000`, every 5 s. The API runs in Compose under the `api`
profile (`make api-up`, port 5662).

**Rules** in [`prometheus/rules/service.yml`](../prometheus/rules/service.yml):

- **`ServiceDown`**: `up{job="telco-churn-api"} == 0` for 1 min, the rule I made fire.
  **It pages:** while it fires, every `/predict` call fails, and with 216 min of budget a month,
  an outage left until the next working day spends all of it. The SLO ratio itself cannot see
  a dead service: with no requests there are no errors. That is why this rule is needed.
- `PredictAvailabilityBudgetBurnFast`, a second rule: the 5xx share of valid requests is above
  14.4 × 0.005 = 0.072 over both 1 h and 5 min (2% of the month's budget in an hour). It also
  pages.

`tests/test_slo.py` checks that the rules' thresholds match `slo.yaml`.
`prometheus/tests/alerts_test.yml` checks with promtool when each rule fires and when it
stays silent. One case has 5% 5xx (under the threshold) plus five times as many 422s as
other requests, and nothing fires; the 422s count on neither side:

```text
$ make alerts-check
Checking /etc/prometheus/rules/service.yml
  SUCCESS: 2 rules found
$ make alerts-test
  test rules /etc/prometheus/tests/alerts_test.yml
  SUCCESS
```

**Firing it:** I stopped the API container and polled the rule every 10 s:

```text
$ date; make api-down
2026-12-09T17:01:36Z
docker compose --profile api stop api
 Container telco-churn-mlops-api-1  Stopping
 Container telco-churn-mlops-api-1  Stopped
  +  1s  up=1  ServiceDown: inactive
  + 11s  up=0  ServiceDown: inactive
  + 22s  up=0  ServiceDown: pending
  + 32s  up=0  ServiceDown: pending
  + 43s  up=0  ServiceDown: pending
  + 53s  up=0  ServiceDown: pending
  + 64s  up=0  ServiceDown: pending
  + 74s  up=0  ServiceDown: pending
  + 85s  up=0  ServiceDown: firing

$ curl -s localhost:5660/api/v1/alerts
{
    "status": "success",
    "data": {
        "alerts": [
            {
                "labels": {
                    "alertname": "ServiceDown",
                    "instance": "api:8000",
                    "job": "telco-churn-api",
                    "service": "telco-churn-api",
                    "severity": "page"
                },
                "annotations": {
                    "description": "Prometheus could not scrape api:8000 for over a minute. Check `docker compose ps api` and its logs; the CRM is getting no scores.",
                    "summary": "telco-churn-api is not answering scrapes"
                },
                "state": "firing",
                "activeAt": "2026-12-09T17:01:43.072605739Z",
                "value": "0e+00"
            }
        ]
    }
}

$ make api-up
 Container telco-churn-mlops-prometheus-1  Healthy
 Container telco-churn-mlops-api-1  Healthy
  firing alerts: 1
  firing alerts: 1
  firing alerts: 0
```

It took 85 s from stopping the container to firing: the first failed scrape (≤ 5 s), the
rule's next evaluation (≤ 15 s), then `for: 1m`. The alert resolved about 20 s after the API
was back. There is no Alertmanager in this stack, so "page" is the `severity` label that a
real routing tree would send to the on-call phone.

---

## R8 — A drift report and a decision

`make drift-report` (`src/mlops_project/drift.py`, policy in [`drift.yaml`](../drift.yaml),
Evidently 0.7.21 in its own `drift` dependency group, so it is not in the serving image):

- **Reference:** `data/processed/train.csv`, the training split of dataset v2,
  **md5 `3b0bfab28a8101b4e4fdd08025a5c235`** (`data/telco_churn.csv.dvc`). The report refuses
  to run if the `.dvc` pointer or `dvc.lock` names another version.
- **Current:** the newest rows of the prediction log, at most 2000
  (`predictions/predictions.jsonl`, written by the API in Compose, git-ignored). Here: the
  1673 test-split customers from R6, rows the model did not train on.
- **Same filter on both sides:** the log holds only records that passed the serving contract,
  so the reference goes through the same `PREDICTION_SCHEMA` and the rows it rejects are
  dropped (none were).
- **Method:** PSI per feature (Evidently bins numeric columns into the reference's deciles).
  **Threshold 0.1** (drifted = PSI > 0.1) for all 19 features. **Below 500 current rows the
  verdict is `INSUFFICIENT`, not `NO_DRIFT`.** PSI does not shrink with window size the way a
  p-value does, so 1673 rows against 5282 cannot make a trivial shift "significant".

```text
$ make drift-report
uv run --frozen python src/main.py drift-report
  reference: data/processed/train.csv (dataset md5 3b0bfab28a8101b4e4fdd08025a5c235): 5282 rows, 5282 after the contract filter
  current  : predictions/predictions.jsonl: newest 1673 of 1673 logged rows, 1673 after the contract filter (store versions {'none': 1673})
  method psi, threshold 0.1 (drifted = statistic > threshold), min_samples 500

  feature            kind              psi  drifted
  MonthlyCharges     numeric        0.0219  no
  TotalCharges       numeric        0.0130  no
  tenure             numeric        0.0078  no
  MultipleLines      categorical    0.0030  no
  StreamingTV        categorical    0.0026  no
  PhoneService       categorical    0.0022  no
  PaymentMethod      categorical    0.0010  no
  Partner            categorical    0.0007  no
  OnlineBackup       categorical    0.0007  no
  TechSupport        categorical    0.0006  no
  StreamingMovies    categorical    0.0006  no
  DeviceProtection   categorical    0.0005  no
  Dependents         categorical    0.0004  no
  gender             categorical    0.0002  no
  InternetService    categorical    0.0001  no
  OnlineSecurity     categorical    0.0001  no
  Contract           categorical    0.0001  no
  SeniorCitizen      categorical    0.0000  no
  PaperlessBilling   categorical    0.0000  no

  VERDICT: NO_DRIFT

  wrote reports/drift.json and reports/drift.html
```

Window sizes: **reference 5282 rows, current 1673 rows**. No feature drifted; the largest
PSI is MonthlyCharges at 0.022, a fifth of the threshold. `reports/drift.json` is committed;
the HTML report is git-ignored.

**Decision: nothing.** Every feature's PSI is under 0.03, so the customers being scored look
like the ones the model learned from. Rolling back or retraining would change a model that
passed its gate on these same customers to fix a problem the data does not show. This is
expected: the current window is a random held-out part of the same snapshot, not a later
month. The report shows the pipeline works and gives the baseline that a real month of
traffic will be compared against.

**Could I measure accuracy on the current window?** Only because of how this window was made:
these 1673 rows are the labelled test split, already scored by the gate (ROC-AUC 0.8461, F1
0.6284). For real traffic, no. The log holds no `customerID` and no label, and whether a
customer churned is known only about a month later. To measure accuracy I would first have to
log a request id the CRM can join to the churn outcome. That is the "collect labels" step I
would add before the first real month.

---

## R9 — Runbook

Everything runs from the repository root in Git Bash with `.env` loaded
(`set -a && . ./.env && set +a`). The cluster commands need the kind cluster `telco` with
KServe (`make kind-up && make kserve-install`, once). Names: service `telco-churn`, gateway
`127.0.0.1:5650`, store `model-store/`, plan `release.yaml`.

### Publish a new version

```bash
# a GO run in the workspace (dvc repro ended in GATE GO), then:
make image                               # refuses unless this run's gate is GO
make model-publish VERSION=v4            # refuses a NO-GO; FORCE=1 only to keep a bad model for tests
make smoke-local VERSION=v4              # in-process smoke test: must say PASS
# or train + gate + publish + restore in one step:
make model-publish-variant VERSION=v4 SET="train.C=0.1"
make store-list                          # v4 listed with GO and its run id
```

Then in `release.yaml`, set `model.candidate: v4` and `model.replaces:` to the version now
serving, and run `make release-check` (it must print `release.yaml is complete.`).

### Deploy it as the canary

```bash
make isvc-canary          # candidate at 0%: new revision, no traffic yet
make canary-shift         # smoke test against the candidate's own address; only on PASS -> canary.percent
make split-measure N=400  # the split as the cluster sees it; v_new should be ~canary.percent
make loadtest             # optional: p95 and errors against release.yaml's load limits
```

`canary-shift` stops with `canary-shift stopped: the smoke test failed, the canary keeps 0%.`
if any check fails. Then the candidate never gets traffic: run `make rollback-reapply`.

### Promote

Only once `release.yaml`'s `promote.when` conditions hold (24 h at 10%, 5xx and p95 within
limits, churn share within 5 points of the old version):

```bash
make promote-canary       # removes canaryTrafficPercent: the candidate takes 100%
make isvc-health          # store_version = the candidate
make split-measure N=200 DECLARED=100
```

Then commit `release.yaml` with the new `replaces`, and update `k8s/inferenceservice.yaml`'s
`STORAGE_URI` to the promoted version, so the base manifest names what is serving.

### Roll back

**During a canary:** first take its traffic away, then (when calm) make the spec name the old
version again.

```bash
make rollback             # canaryTrafficPercent -> 0; took 0.3 s, 100% to the old revision after 1.2 s
make isvc-status          # traffic split: old revision 100%, tag=prev
make isvc-health          # store_version = the old version (look at "revision")
make split-measure N=400 DECLARED=0   # every answer from the old version: 400 of 400 here
make rollback-reapply     # new revision of model.replaces at 0%, smoke test, then 100% (23 s)
```

**After a promotion** (the old revision no longer has traffic to fall back to):

```bash
make rollback-reapply     # 24 s; the promoted version keeps serving until the old one passes its smoke test
make isvc-health
```

Never `kubectl apply -f k8s/inferenceservice.yaml` on its own after a canary: for the seconds
until the new revision is ready it sends 100% to the newest ready revision, the candidate (R5).

**It worked when:** `isvc-status` shows the old revision at 100%; `isvc-health` reports the old
`store_version` and run; `split-measure` counts no answer from the candidate.

**Afterwards** (the rollback does not do these, see R5 step 5): set `release.yaml`'s
`model.candidate` to something else, restore `metrics/baseline.json` if it was refreshed for
the candidate, and tell the CRM team which revision answered during the canary (every
response names `store_version` and `revision`).

### Monitoring

```bash
make api-up               # the API in Compose (port 5662), scraped by Prometheus (5660)
make targets              # scrape target health
make alerts               # pending/firing alerts as JSON
make slo-budget           # the SLO and its 216-minute budget
make drift-report         # Evidently: training split vs the prediction log
```

### Clean up

```bash
make kind-down            # deletes the cluster; model-store/ stays on disk
make api-down
```
