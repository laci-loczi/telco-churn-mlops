# HW3: Orchestration

The training pipeline now runs as a Prefect flow, `telco-churn-training`. It runs from the
terminal or on a cron schedule. Every run is recorded twice: in the Prefect server, as flow and
task runs, and in a JSON line in `reports/flow_runs.jsonl`. The HW2 gate still decides whether a
model can be published.

```text
check_params_committed -> wait_for_mlflow -> [pull_data] -> run_pipeline -> read_params_used
    -> enforce_gate -> [push_data] -> [register_model]          + record_run on every path
```

`run_pipeline` is `dvc repro`, which runs `validate -> prepare -> train -> evaluate -> gate`.
The steps in brackets depend on flow parameters.

| Path | What |
| --- | --- |
| `src/mlops_project/flows.py` | the flow, the scheduled entry point, `serve()` |
| `src/mlops_project/tasks.py` | the nine tasks and their retry policies |
| `src/mlops_project/orchestration.py` | the logic as plain functions, with no Prefect import |
| `src/mlops_project/history.py` | `src/main.py history`: the R7 numbers, read from the server |
| `compose.yaml`, `init-prefect-db.sh`, `.env.example` | the Prefect server and its database |
| `tests/test_orchestration.py` | 21 flow tests, which need no Docker |

The new modules are not dependencies of any DVC stage. Adding the flow did not make `dvc repro`
re-run anything, so the committed HW2 outputs stay valid.

---

## Setup (fresh clone)

```bash
uv sync --locked --all-groups
uv run --frozen pytest -q             # Docker stopped: 71 passed, 1 skipped (a live-MLflow test)
cp .env.example .env                  # the placeholder values work as they are
set -a && . ./.env && set +a          # export AWS_* (DVC) and PREFECT_API_URL
docker compose up -d --wait           # postgres, s3, mlflow, prefect: all healthy

# data: rebuild dataset v2 from the public IBM file. The bytes are identical, so the md5 matches
# the committed pointer (3b0bfab2...). Then seed your own empty Silo so `dvc pull` works.
uv run python src/main.py make-data --version 2
uv run dvc add data/telco_churn.csv   # same md5: the pointer file does not change
uv run dvc push

uv run python src/main.py flow        # the flow, manual: ends "flow finished: verdict GO"
```

You do not need any private files or credentials. The data comes from
`raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d`, and every secret is a
placeholder in `.env.example`. The Prefect UI is at http://127.0.0.1:5620, and MLflow is at
http://127.0.0.1:5600.

**Restore after any run that trained.** A run that trains logs a new MLflow run. That changes
the committed `models/run.json`, `reports/gate.json` and `dvc.lock`. The DVC config has
`autostage = true`, so `dvc.lock` is also **staged**. On a fresh clone even the first run
trains, because the model is not in Git. One command restores the committed state:

```bash
git restore --staged --worktree -- params.yaml dvc.lock metrics models/run.json reports data/telco_churn.csv.dvc
uv run dvc checkout --force
git status --short                    # empty
```

**Existing Postgres volume.** `init-prefect-db.sh` only runs when the volume is first created.
If your volume is older than HW3, create the database once:
`docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "CREATE DATABASE prefectdb"'`.
Do not use `down -v`, which would also delete MLflow's data.

### Commands

| Command | What |
| --- | --- |
| `uv run python src/main.py flow [--pull] [--push] [--register] [--require-committed]` | manual run |
| `uv run python src/main.py flow --scheduled` | **the deployment's entry point and parameters**, run now |
| `uv run python src/main.py serve [--cron "0 3 * * 1"]` | create the deployment and execute its runs (Ctrl-C stops it) |
| `uv run python src/main.py runs [--last N]` | the run records (`reports/flow_runs.jsonl`) |
| `uv run python src/main.py history` | flow/task runs by state, retries, scheduled runs, deployments |
| `uv run python src/main.py registry` | registered versions and the alias |

The CLI refuses to run a flow without the Prefect server. With no `PREFECT_API_URL`, Prefect
would start a temporary server and lose the run history.

---

## R1: The flow and the server

- `@flow training_flow` in `flows.py`, with `@task`s in `tasks.py`.
- **Prefect server** in `compose.yaml`: `prefecthq/prefect:3.8.2-python3.12`, with the client
  pinned to `prefect==3.8.2` in `pyproject.toml`. A test
  (`test_prefect_client_and_server_image_are_the_same_version`) fails if the two pins differ.
  The server stores its data in a second database, `prefectdb`, in the existing Postgres
  container (`PREFECT_SERVER_DATABASE_CONNECTION_URL`). That database lives in the named
  volume, so it survives a restart.
- `PREFECT_API_URL=http://127.0.0.1:5620/api` is in `.env.example`, with the `/api` suffix.
  Port 5620 continues the project's 56xx block.
- `pyproject.toml` has one more pin: `[tool.uv] constraint-dependencies = ["fastapi==0.141.1"]`.
  Without it, uv resolved FastAPI 0.165, and Prefect 3.8.2's server code failed to import:
  `TypeError: Body() got an unexpected keyword argument 'min_items'`. That server code also runs
  in-process under `prefect_test_harness`, so every harness test errored. 0.141.1 is the version
  the course's Week 8 lab locks with the same mlflow and prefect pins.

**Why `dvc repro` is one task.** DVC already holds this pipeline's graph by content: it skips a
stage whose inputs have not changed. One Prefect task per stage would put two schedulers in
charge of one graph. Prefect would either re-run unchanged stages or have to ask DVC anyway
(`dvc repro -s <stage>`), and the stage order would then live in two places. For this project
the per-stage information is still available. `run_pipeline` logs DVC's output line by line and
parses it into `ran / skipped / failed / not_reached`. That summary appears in the task log and
in the run record (see R5). Splitting would pay off only if stages needed different retry
policies or different machines. Here every stage is local and deterministic, so none of them
should retry.

## R2: Retry policy

Only tasks that cross the network **and** fail in ways that can succeed on a second try get
retries. Each policy is a named dict at the top of `tasks.py`. A test checks that exactly these
four tasks retry, with growing delays and jitter.

| Task | Retries | Why |
| --- | --- | --- |
| `check_params_committed` | no | `git status` on a local file. It answers the same every time. |
| `wait_for_mlflow` | **4**, exponential 2/4/8/16 s, jitter 0.5 | A network health check, read-only and idempotent. It covers an MLflow restart (≈15 s). Without it, `train` would quietly skip MLflow logging, and the gate would then refuse a model with no run id. |
| `pull_data` | **3**, exponential 2/4/8 s, jitter 0.5, `retry_condition_fn` | `dvc pull` from Silo: network, and idempotent because objects are content-addressed. The condition skips retries for errors a retry cannot fix (bad credentials, missing object, bad config). |
| `run_pipeline` | no | `dvc repro` is local and deterministic. A failing stage (bad data, a code bug, a NO-GO) fails the same way again. Retrying would also log another MLflow run each time. |
| `read_params_used` | no | reads `dvc.lock` |
| `enforce_gate` | no | A verdict is an answer, not a glitch. |
| `push_data` | **3**, same as `pull_data` | `dvc push`: network, idempotent (same content, same key). |
| `register_model` | **2**, exponential 3/6 s, jitter 0.5 | MLflow registry over the network. **Not idempotent** (below). It retries only because the operation was made safe to repeat. |
| `record_run` | no | Appends a line to a local file. Not idempotent (a retry after a partial write duplicates the line), and a full disk is not transient. |

**The non-idempotent operation: `register_model`.** `mlflow.register_model()` creates a **new
model version on every call**. Suppose the request reaches MLflow, the version is created, and
the response is lost. A plain retry would then register a second version of the same run, and
the alias would move to the duplicate. Nothing would fail, but the registry would show two
models where there is one. `registry.register()` makes the retry safe by **looking first**. It
searches the versions of `telco-churn-classifier` for one with this run id, and if one exists it
reuses it instead of creating a new version. Moving the alias (`set_registered_model_alias`) is
idempotent. One case is not covered: two runs registering the *same* run id at the same moment
could both find nothing and both create a version. MLflow has no idempotency key that would
close that. A single scheduled process, with registration kept out of the schedule (R4), makes
that case unlikely in practice.

Two other operations are not idempotent and get no retries for that reason. `record_run`
appends a line. `train`, inside `run_pipeline`, logs a new MLflow run on every execution.

## R3: Parameters in a commit

- Hyperparameters live in `params.yaml`, which Git tracks and DVC hashes. Earlier commits
  changed them: `f17f2c4` (HW1) set `train.class_weight: none -> balanced`.
- **Each run records the values it used**: `params_used` comes from `dvc.lock` (the `train`
  stage's params), not from `params.yaml`. It also records `params_yaml: committed|uncommitted`.
  `git status --porcelain -- params.yaml` decides this and catches both staged and unstaged
  changes. The MLflow run says it as well: its `git_dirty` tag is `true` for a model trained
  from an uncommitted file.
- **Flow parameters** choose what a run does: `pull`, `push`, `register_model_version` and
  `require_committed_params`. None of them reaches the model. Hyperparameters cannot be passed
  to the flow.
- **Manual command:** `uv run python src/main.py flow` (plus any flags). It may use an
  uncommitted file, and its record says so.
- **Scheduled entry point:** `uv run python src/main.py flow --scheduled` calls the flow with
  `SCHEDULED_PARAMETERS` (`pull=True, push=True, register_model_version=False,
  require_committed_params=True`). That is the same dict `serve()` gives the deployment. Its
  first check refuses an uncommitted `params.yaml` before any other task starts, and the error
  says how to fix it.

**Demonstration.** Run it from a clean tree in a disposable clone, after Setup:

```bash
# 1. change a hyperparameter without a commit, run manually
sed -i 's/^  C: 1.0$/  C: 0.5/' params.yaml
uv run python src/main.py flow
uv run python src/main.py runs --last 1

# 2. the scheduled entry point refuses before training
uv run python src/main.py flow --scheduled          # exits 1
uv run python src/main.py runs --last 1

# 3. commit (a local identity just for this commit) and run again
git -c user.name="HW3 Grader" -c user.email=grader@example.com commit -m "params: train.C 1.0 -> 0.5" params.yaml
uv run python src/main.py flow --scheduled
uv run python src/main.py runs --last 1

# restore the run outputs; the demonstration commit stays
git restore --staged --worktree -- dvc.lock metrics models/run.json reports data/telco_churn.csv.dvc
uv run dvc checkout --force
git status --short                                  # empty
```

Output from a fresh clone with its own fresh stack, run exactly as above:

```text
# step 1: train ran with C=0.5; the record says uncommitted
run_pipeline - DVC stages ran=['train', 'evaluate', 'gate'] skipped=['validate', 'prepare'] failed=None
lavender-koel [manual] | status=COMPLETED | params.yaml uncommitted | random_seed=42, train.C=0.5,
  train.class_weight=balanced, train.family=logreg, ... | gate=GO

# step 2: refused in the first task; nothing else started
check_params_committed - params.yaml is uncommitted
Flow run 'glistening-moth' - Finished in state Failed('... UncommittedParams ...')
FLOW FAILED: UncommittedParams: params.yaml has uncommitted changes (staged or unstaged), so this
  run refuses to train: a scheduled model must come from a configuration that is in Git. Fix: commit
  the change (`git add params.yaml && git commit -m "..."`) or undo it (`git restore --staged
  --worktree params.yaml`), then run again. For an experiment, run the flow manually without
  --scheduled; its record will say "uncommitted".
glistening-moth [manual] | status=FAILED | failed_task=check_params_committed | params.yaml uncommitted

# step 3: committed (d270c42 "params: train.C 1.0 -> 0.5"), same entry point
check_params_committed, wait_for_mlflow, pull_data, run_pipeline, read_params_used, enforce_gate,
  push_data, record_run: all Completed
dandelion-caribou [manual] | status=COMPLETED | params.yaml committed | random_seed=42, train.C=0.5, ... | gate=GO

# restore: git status --short printed nothing
```

In step 3, `dvc repro` re-trained nothing (`ran=[]`). Step 1 had already built a model from
byte-identical inputs, so DVC reused it. The record says `committed` correctly, because the
configuration in Git now produces exactly that model. But the MLflow run that model came from
was logged in step 1, with `git_dirty=true`:

```text
lavender-koel     uncommitted -> MLflow run 2c9133e5  param C = 0.5  tag git_dirty = true
dandelion-caribou committed   -> MLflow run 2c9133e5  param C = 0.5  tag git_dirty = true
```

The Git commit and the training run are therefore separate facts, and the record keeps both:
`params_yaml` describes the configuration at run time, and `mlflow_run_id` points to the run
that built the model.

## R4: A schedule

```bash
uv run python src/main.py serve                     # cron "0 3 * * 1" (Monday 03:00), Europe/Budapest
uv run python src/main.py serve --cron "* * * * *"  # every minute, used for the evidence below
```

`serve()` creates the deployment `telco-churn-training/weekly-retrain` with
`SCHEDULED_PARAMETERS`. The same process then polls the server and runs each due flow run.
There is no work pool and no worker. The schedule never registers a model. A GO from the gate
is necessary for a release but not sufficient, and a model trained at 03:00 that nobody has
looked at should not move `@staging`.

**Evidence** (`uv run python src/main.py history`, times in UTC, so 17:08:59 in Budapest):

```text
scheduled flow runs started by a deployment's schedule (0 more planned, not started):
  hopping-barracuda            Completed  started 2026-12-09T16:08:59+00:00  deployment weekly-retrain
  fluffy-puma                  Completed  started 2026-12-09T16:09:59+00:00  deployment weekly-retrain
```

Their records carry the trigger:
`hopping-barracuda [deployment:weekly-retrain] | status=COMPLETED | params.yaml committed | ... | gate=GO`.

**If the schedule stops starting runs.** It depends on how it stops, and in both cases nobody is
told:

- **`serve` stopped with Ctrl-C.** Prefect pauses the schedule (`pause_on_shutdown=True`) and
  deletes the runs it had planned. There is no Late run, no Failed run and no row at all. A
  dashboard of failures stays green.
- **`serve` killed, or the machine off.** I observed this case. I stopped the evidence run with
  `timeout` (SIGTERM, not Ctrl-C), so the schedule stayed **active** with nobody executing it.
  Within 150 s the server had queued **61** future runs as `Scheduled`. Each would turn `Late`
  at its start time and stay there. I deleted them and set the deployment back to the weekly
  cron, paused.

The schedule stops being visible exactly when it stops working. Today only a person reading the
Prefect UI, `history` or `runs` would notice. The fix is an alert on **absence**: "no
`COMPLETED` record from `deployment:weekly-retrain` in the last 8 days", or "any Late run of this
deployment". The project's owner (me) should receive it. It belongs with the HW5 monitoring
work.

## R5: Record failures

Every run, whatever its outcome, ends in `record_run`. The flow calls it in `finally`, after an
`except` that records the error and re-raises it, so the Prefect run still ends `Failed`.
`record_run` appends one JSON line to `reports/flow_runs.jsonl` (git-ignored) and logs the same
line in a fixed format, `FLOW-RUN-RECORD {json}`, into the Prefect run log. A record holds:
`status` (`COMPLETED` / `NO-GO` / `FAILED`), `failed_task`, `error`, `tasks_completed`,
`dvc_stages` (`ran/skipped/failed/not_reached`), `params_used`, `params_yaml`, `git_commit`,
`mlflow_run_id`, `gate_verdict`, `registered_version`, `trigger` (manual or which deployment),
the flow parameters and the start and finish times.

**Demonstration:** a duplicated customer row breaks the ingestion contract inside the flow, at
DVC's `validate` stage.

```bash
sed -n 2p data/telco_churn.csv >> data/telco_churn.csv     # duplicate customerID
uv run python src/main.py flow                              # exits 1
uv run python src/main.py runs --last 1
tail -1 reports/flow_runs.jsonl

# restore: dvc repro had re-hashed the source and REWRITTEN the pointer, so restore the pointer
# first, then check the data out from the cache
git restore --staged --worktree -- data/telco_churn.csv.dvc dvc.lock metrics models/run.json reports
uv run dvc checkout --force
md5sum data/telco_churn.csv                                 # 3b0bfab28a8101b4e4fdd08025a5c235
git status --short                                          # empty
```

Output (flow run `screeching-hog`; the fresh clone's run `keen-bison` was the same):

```text
check_params_committed - Finished in state Completed()
wait_for_mlflow        - Finished in state Completed()
run_pipeline - dvc | Verifying data sources in stage: 'data\telco_churn.csv.dvc'
run_pipeline - dvc | Running stage 'validate':
run_pipeline - dvc | IngestionSchema: FAILED on 7044 rows
run_pipeline - dvc |   FAIL customerID  field_uniqueness  rows=2 first=[0, 7043] values=['7590-VHVEG', '7590-VHVEG']
run_pipeline - dvc | REFUSED: data contract failed: 1 check(s)
run_pipeline - dvc | ERROR: failed to reproduce 'validate': failed to run: uv run python src/main.py validate, exited with 1
run_pipeline - DVC stages ran=['validate'] skipped=[] failed=validate not_reached=['prepare', 'train', 'evaluate', 'gate']
run_pipeline - Finished in state Failed("... PipelineFailed: dvc repro failed at stage 'validate' (exit 255) ...")
record_run   - Finished in state Completed()
Flow run 'screeching-hog' - Finished in state Failed(...)
```

- **Prefect tasks that ran:** `check_params_committed`, `wait_for_mlflow`, `run_pipeline`
  (Failed) and `record_run`.
- **Tasks that never started:** `read_params_used`, `enforce_gate`, `push_data` and
  `register_model`. They have no task run.
- **DVC stages:** `validate` ran and failed. `prepare`, `train`, `evaluate` and `gate` never
  started, so no model was trained and MLflow logged no run.

The record:

```json
{"dvc_stages": null, "error": "PipelineFailed: dvc repro failed at stage 'validate' (exit 255); stages never started: ['prepare', 'train', 'evaluate', 'gate']\n  REFUSED: data contract failed: 1 check(s)\n  ERROR: failed to reproduce 'validate': failed to run: uv run python src/main.py validate, exited with 1", "failed_task": "run_pipeline", "finished_at": "2026-12-09T16:12:30+00:00", "flow_run": "screeching-hog", "gate_verdict": null, "git_commit": "0a7daf86ced015e99d4e46022ddb676d4599a394", "mlflow_run_id": null, "parameters": {"pull": false, "push": false, "register_model_version": false, "require_committed_params": false}, "params_used": null, "params_yaml": "committed", "registered_version": null, "started_at": "2026-12-09T16:12:26+00:00", "status": "FAILED", "tasks_completed": ["check_params_committed", "wait_for_mlflow"], "trigger": "manual"}
```

(`dvc_stages` was still `null` in this record. The failing task now also passes its stage
summary to the record, and a test checks that.)

**One thing the restore must handle.** `dvc repro` did not just fail. Its "Verifying data
sources" step re-hashed the corrupted CSV, **rewrote `data/telco_churn.csv.dvc` with the bad
md5** and cached the bad bytes. Running `dvc checkout` first therefore restores the *corrupted*
file. The pointer has to come back from Git first, as in the commands above.

## R6: The gate still decides

The flow cannot publish a refused model. Two checks stand in the way:

1. `enforce_gate` runs `registry.publish_decision()`, the same function HW2's `register` uses.
   It raises `GateRefused` unless `reports/gate.json` is a GO **for the run in
   `models/run.json`**. `push_data` and `register_model` come after it, so on a NO-GO they never
   start.
2. `register_model` calls `registry.register()`, which checks the verdict again before any
   registry call.

`run_pipeline` treats a `dvc repro` that failed **at the gate stage** as an answer, not a fault.
It returns, and `enforce_gate` then fails with the gate's reasons. The record's status is
`NO-GO`, which keeps a refusal apart from a crash (`FAILED`).

**Demonstration** (an uncommitted change makes the model worse; manual run that asks to
register):

```bash
sed -i 's/^  class_weight: balanced  # none | balanced$/  class_weight: none      # none | balanced/' params.yaml
uv run python src/main.py registry
uv run python src/main.py flow --register           # exits 1
uv run python src/main.py runs --last 1
uv run python src/main.py registry                  # unchanged
git restore --staged --worktree -- params.yaml dvc.lock metrics models/run.json reports
uv run dvc checkout --force
git status --short                                  # empty
```

```text
telco-churn-classifier: 2 version(s); aliases {'staging': '2'}          # before
run_pipeline - DVC stages ran=['train', 'evaluate', 'gate'] skipped=['validate', 'prepare'] failed=gate
run_pipeline - dvc | GATE NO-GO (criteria 1.0.0): 11 passed, 3 failed, 1 SKIPPED
run_pipeline - dvc |   FAIL     floor.recall                 observed=0.5567, threshold=0.7
run_pipeline - dvc |   FAIL     slice.contract.One year      f1=0.0, gap=0.6054
run_pipeline - dvc |   FAIL     slice.tenure_band.49-72m     f1=0.125, gap=0.4804
enforce_gate - gate: gate verdict is NO-GO: floor.recall; slice.contract.One year; slice.tenure_band.49-72m
enforce_gate - Finished in state Failed('... GateRefused ...')
Flow run 'modest-coyote' - Finished in state Failed('... GateRefused: gate verdict is NO-GO ...')
modest-coyote [manual] | status=NO-GO | failed_task=enforce_gate | params.yaml uncommitted |
  ..., train.class_weight=none, ... | gate=NO-GO
telco-churn-classifier: 2 version(s); aliases {'staging': '2'}          # after: nothing registered or promoted
```

`register_model` has no task run in `modest-coyote`. The registry still has 2 versions, with
`@staging` on v2. In the fresh clone the same demonstration showed `0 version(s)` before and
after.

## R7: Run history

From the Prefect server after all the demonstrations (`uv run python src/main.py history`, also
visible in the UI). The R3 runs with the demonstration commit ran in the disposable clone,
against its own server. Step 2 of R3 (the refusal, `benevolent-clam`) was also run here.

```text
flow `telco-churn-training`
flow runs: 8  Completed 5, Failed 3
task runs: 50  Completed 48, Failed 2
task runs by task and state:
  check_params_committed   Completed  8
  enforce_gate             Completed  5
  enforce_gate             Failed     1      <- R6 NO-GO (modest-coyote)
  pull_data                Completed  4
  push_data                Completed  4
  read_params_used         Completed  6
  record_run               Completed  8      <- every run, including the 3 Failed ones
  run_pipeline             Completed  6
  run_pipeline             Failed     1      <- R5 bad data (screeching-hog)
  wait_for_mlflow          Completed  7
task runs that needed more than one attempt:
  wait_for_mlflow-ce8          attempts=4 Completed started 2026-12-09T16:07:48+00:00
scheduled flow runs started by a deployment's schedule (0 more planned, not started):
  hopping-barracuda            Completed  started 2026-12-09T16:08:59+00:00  deployment weekly-retrain
  fluffy-puma                  Completed  started 2026-12-09T16:09:59+00:00  deployment weekly-retrain
deployments:
  telco-churn-training/weekly-retrain  paused=True  parameters={'pull': True, 'push': True, 'register_model_version': False, 'require_committed_params': True}
    schedule: cron '0 3 * * 1' Europe/Budapest active=False
```

The three Failed flow runs are the R6 NO-GO, the R5 bad data, and the R3 refusal. The refusal
fails in the flow body after `check_params_committed` completed, so it adds no failed task run.

**The retry was real.** I stopped MLflow (`docker compose stop mlflow`) and started the
scheduled entry point (flow run `therapeutic-frogmouth`), then started MLflow again 3 s later:

```text
17:07:48.955 wait_for_mlflow-ce8 - ConnectionError('MLflow not reachable at http://127.0.0.1:5600') - Retry 1/4 will start 2 second(s) from now
17:07:50.977 wait_for_mlflow-ce8 - ConnectionError(...) - Retry 2/4 will start 4 second(s) from now
17:07:54.984 wait_for_mlflow-ce8 - ConnectionError(...) - Retry 3/4 will start 8 second(s) from now
17:08:03.023 wait_for_mlflow-ce8 - Finished in state Completed()
```

That is 4 attempts with growing delays (2, 4, 8 s), and the flow run then completed with GO.
The first try used Silo instead (`docker compose stop s3`) and showed no retry: `dvc pull` found
everything in the local cache and never touched the network. A retry policy only shows itself
when the call really goes over the network.

## R9: Tests

`tests/test_orchestration.py` has 21 tests. They pass with Docker stopped and no Prefect server
(`uv run --frozen pytest -q`: 71 passed, 1 skipped). The logic is plain functions in
`orchestration.py`, and the decorators sit at the edge:

- **Plain functions and `task.fn`:** the client/server pin; which tasks retry, with backoff and
  jitter; transient vs permanent dvc errors; staged **and** unstaged `params.yaml` changes, in a
  temporary Git repo; `params_used` coming from `dvc.lock`, not `params.yaml`; a gate refusal
  told apart from a pipeline fault; the record appending one line per run.
- **Real flow runs** (`prefect_test_harness`, with stub tasks): the scheduled parameters run the
  whole chain and never register; the scheduled entry point refuses an uncommitted file before
  `pull_data` and `run_pipeline`; a manual run with an uncommitted file completes and says
  `uncommitted`; a NO-GO never reaches `push_data` or `register_model`; a pipeline failure is
  recorded (`failed_task`, `tasks_completed`, the DVC stages) and the run still fails; the flow
  parameters pass `validate_parameters` the way a scheduled run is checked.
- **Retries counted on real task runs** of the project's own tasks: `wait_for_mlflow` with MLflow
  down twice succeeds on attempt 3; with MLflow always down it makes `retries + 1` attempts
  and fails. `pull_data` makes 4 attempts on a connection error and 1 on a missing object, which
  shows the `retry_condition_fn` working. These use
  `.with_options(retry_delay_seconds=0, retry_jitter_factor=0)`, so the attempt counts are real
  and no time is spent waiting.

---

## What the orchestrator cannot tell you

- **Whether the model is any good next month.** Prefect reports `Completed` and the gate reports
  GO on a held-out split of the *same* IBM snapshot. Churn labels arrive a month later, and
  nothing here compares predictions with what customers actually did. The gate's known weak
  spots stay invisible to the orchestrator: One-year contracts score F1 0.26, and Two-year
  customers (10 churners) are skipped altogether.
- **Whether a scheduled run did anything.** The dataset is a static snapshot. Every weekly run
  pulls the same md5, `dvc repro` skips all five stages, and Prefect shows a green `Completed`.
  `Completed` means "nothing failed", not "a model was retrained on new data". Only the record's
  `dvc_stages.ran` (empty) shows the difference.
- **That a run is missing.** A stopped or killed `serve` process leaves no failed run: R4 showed
  either no row at all or a growing pile of `Scheduled`/`Late` runs. No one is paged in either
  case.
- **What happens inside `dvc repro`.** Prefect sees one task. The per-stage view comes from
  parsing DVC's log text. If a DVC upgrade changes the wording ("Running stage", "failed to
  reproduce"), the summary turns empty without any error. A NO-GO might then be treated as a
  `FAILED` pipeline (still refused, but labelled as the wrong kind of failure).
- **Whether "committed" means the model was trained from a commit.** The R3 step 3 run is
  `committed`, but it reused a model that DVC built during the uncommitted experiment (MLflow
  `git_dirty=true`). Prefect has no notion of where an artifact came from. That information is
  in DVC and MLflow.
- **The registry's real state.** If `register_model` exhausts its retries after the server had
  in fact created the version, Prefect says `Failed` while the registry holds a new version.
  Look in MLflow, not in Prefect.
- **A hung call.** No task has `timeout_seconds`. A `dvc push` stuck on a half-open connection
  stays `Running` indefinitely, and the retries never trigger because nothing failed.
- **Anything after the record is written.** The failure record is a file on one machine.
  Nobody receives it, it is not backed up, and with a work pool (a fresh container per run) it
  would be lost along with the container. Prefect's history is in the same Postgres instance as
  MLflow's, so losing that volume loses both.
