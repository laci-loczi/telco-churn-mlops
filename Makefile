# HW4: serving, rollout and monitoring for the telco churn model.
# Adapted from the course's Lab 9-12 Makefiles. Every target is a thin wrapper around
# `uv run python src/main.py <command>` or kubectl/docker; docs/hw4.md shows the output.
# Needs GNU make and a POSIX shell (Git Bash on Windows).

.PHONY: sync test up down repro serve-api image run-image model-publish \
        model-publish-variant store-list release-check smoke-local kind-up kind-down \
        kserve-install kserve-status isvc-deploy isvc-canary canary-shift isvc-status \
        isvc-url isvc-health smoke split-measure loadtest promote-canary rollback \
        rollback-reapply _job api-up api-down traffic metrics-show slo-budget alerts-check \
        alerts-test prom-reload targets alerts drift-report

# .env is sourced by the shell; DVC reads the AWS_* names from it.
DOTENV = set -a && . ./.env && set +a
PY     = uv run --frozen python src/main.py
IMAGE  = telco-churn-api:local

sync:
	uv sync --locked --all-groups

## Every test; none needs Docker, a cluster or the dataset.
test:
	uv run --frozen pytest -q

up:
	docker compose up -d --wait

## Stop the stack; the data stays in the volumes (never `down -v`).
down:
	docker compose --profile api down

repro:
	$(DOTENV) && uv run --frozen dvc repro

# ── R1 / R2: the service and its image ───────────────────────────────────────

## The service on the host, port 5641, serving the working tree's model.
serve-api:
	$(PY) serve-api --port $(or $(PORT),5641)

## Build the serving image. Refuses unless reports/gate.json is a GO for models/run.json.
image:
	@set -e; \
	  eval "$$($(PY) bake-info)"; \
	  echo "model: run=$$RUN_ID gate=$$GATE_VERDICT criteria=$$CRITERIA_VERSION registry version=$$MODEL_VERSION"; \
	  if [ "$$GATE_VERDICT" != "GO" ]; then \
	    echo; \
	    echo "REFUSING to build $(IMAGE): the recorded gate verdict is '$$GATE_VERDICT' ($$GATE_REASON)."; \
	    echo "An image is a release, and only a model with a GO for its own run may be released."; \
	    exit 1; fi; \
	  docker build -f serve.Dockerfile -t $(IMAGE) \
	    --build-arg RUN_ID="$$RUN_ID" --build-arg GATE_VERDICT="$$GATE_VERDICT" \
	    --build-arg CRITERIA_VERSION="$$CRITERIA_VERSION" --build-arg MODEL_VERSION="$$MODEL_VERSION" .

## Run the image alone, port 5642.
run-image:
	docker run --rm -p $(or $(PORT),5642):8000 --name telco-churn-api $(IMAGE)

# ── R3: the model store and the rollout plan ─────────────────────────────────

## Publish the current model as VERSION (default v1). FORCE=1 publishes a NO-GO model.
model-publish:
	$(PY) model-publish --store-version $(or $(VERSION),v1) $(if $(FORCE),--force,)

## Retrain with SET="train.C=0.1 ...", publish as VERSION, restore the committed state.
model-publish-variant:
	$(DOTENV) && $(PY) model-publish-variant --store-version $(VERSION) \
	  $(foreach s,$(SET),--set $(s)) $(if $(FORCE),--force,)

store-list:
	$(PY) store-list

release-check:
	@$(PY) release-check

RELEASE = uv run --frozen --quiet python src/main.py release-value --key

# ── R4: the smoke test ───────────────────────────────────────────────────────

## In-process, against a store version. No server, no cluster. Exits 1 on any failure.
smoke-local:
	$(PY) smoke --store-version $(or $(VERSION),v1) \
	  --min-spread $$($(RELEASE) smoke.min_probability_spread)

# ── R5: kind + KServe ────────────────────────────────────────────────────────

CLUSTER = telco
KUBECTL = kubectl --context kind-$(CLUSTER)
ISVC    = telco-churn
ISVC_HOST = $(ISVC).default.example.com
GATEWAY = http://127.0.0.1:5650
ISVC_INTERNAL = http://$(ISVC)-predictor.default.svc.cluster.local
ISVC_LATEST   = http://latest-$(ISVC)-predictor.default.svc.cluster.local

KSERVE_VERSION   = v0.20.0
KSERVE_INSTALLER = kserve-knative-mode-full-install-with-manifests.sh
KSERVE_SHA256    = 3316776068a5d52ef74ce0dfe152f690102ba226ac8e67e9bb6fe8ebcfa39ff2
KSERVE_URL       = https://github.com/kserve/kserve/releases/download/$(KSERVE_VERSION)/$(KSERVE_INSTALLER)

## Create the cluster; it mounts ./model-store into the node. Stop the Compose stack first.
kind-up:
	@mkdir -p model-store
	kind create cluster --config k8s/kind-cluster.yaml
	$(KUBECTL) cluster-info

kind-down:
	kind delete cluster --name $(CLUSTER)

## cert-manager, Istio, Knative and KServe (Lab 10's installer, checked against its hash).
## The installer supports only Linux and macOS, so it runs in a Linux container on kind's
## Docker network, with the cluster's internal kubeconfig (git-ignored, like all of .kserve/).
## Istio's Helm repository on storage.googleapis.com answers 403 (since Dec 2026), so the
## checked installer is copied with its three Istio charts taken from Istio's OCI registry
## instead: the same charts at the same version (ISTIO_VERSION=1.27.1). Nothing else changes.
KSERVE_RUNNER = alpine/k8s:1.34.1
ISTIO_OCI     = oci://gcr.io/istio-release/charts
kserve-install: .kserve/$(KSERVE_INSTALLER)
	sed -e 's|^\( *\)helm repo add istio .*|\1true  # patched: chart repo gone, charts come from $(ISTIO_OCI)|' \
	    -e 's| istio/base | $(ISTIO_OCI)/base |' -e 's| istio/istiod | $(ISTIO_OCI)/istiod |' \
	    -e 's| istio/gateway | $(ISTIO_OCI)/gateway |' \
	    .kserve/$(KSERVE_INSTALLER) > .kserve/installer-istio-oci.sh
	@diff .kserve/$(KSERVE_INSTALLER) .kserve/installer-istio-oci.sh || true
	kind get kubeconfig --name $(CLUSTER) --internal > .kserve/kubeconfig
	MSYS_NO_PATHCONV=1 docker run --rm --network kind -e NO_COLOR=1 -e KUBECONFIG=/work/kubeconfig \
	  -v "$$(pwd -W 2>/dev/null || pwd)/.kserve:/work" -w /work $(KSERVE_RUNNER) \
	  bash installer-istio-oci.sh
	$(KUBECTL) patch svc istio-ingressgateway -n istio-system \
	  -p '{"spec":{"ports":[{"name":"http2","port":80,"nodePort":30080}]}}'
	@$(MAKE) --no-print-directory kserve-status

.kserve/$(KSERVE_INSTALLER):
	@mkdir -p .kserve
	curl -sSL -o $@ $(KSERVE_URL)
	@echo "$(KSERVE_SHA256)  $@" | sha256sum -c - || { echo "checksum mismatch: not running it"; rm -f $@; exit 1; }

kserve-status:
	@for ns in cert-manager istio-system knative-serving kserve; do \
	  printf "  %-16s %s pod(s) running\n" "$$ns" \
	    "$$($(KUBECTL) get pods -n $$ns --no-headers 2>/dev/null | grep -c ' Running ')"; done

## Load the image into kind, create the store volume, deploy model.replaces (v1).
isvc-deploy:
	kind load docker-image $(IMAGE) --name $(CLUSTER)
	$(KUBECTL) apply -f k8s/model-store.yaml
	$(KUBECTL) apply -f k8s/inferenceservice.yaml
	$(KUBECTL) wait --for=condition=Ready inferenceservice/$(ISVC) --timeout=300s
	@$(MAKE) --no-print-directory isvc-url

## The canary manifest at 0%. VERSION defaults to model.candidate in release.yaml.
isvc-canary:
	sed -e "s|pvc://telco-models/v[0-9]*|pvc://telco-models/$(or $(VERSION),$$($(RELEASE) model.candidate))|" \
	    -e 's|canaryTrafficPercent: *[0-9]*|canaryTrafficPercent: 0|' \
	    k8s/inferenceservice-canary.yaml | $(KUBECTL) apply -f -
	$(KUBECTL) wait --for=condition=Ready inferenceservice/$(ISVC) --timeout=300s
	@$(MAKE) --no-print-directory isvc-status

## Smoke-test the newest revision at its own address, then give it canary.percent.
## FORCE=1 skips the smoke test (what a careless colleague does).
canary-shift:
	@if [ -z "$(FORCE)" ]; then \
	  $(MAKE) --no-print-directory smoke VERSION=$(or $(VERSION),$$($(RELEASE) model.candidate)) || \
	  { echo; echo "  canary-shift stopped: the smoke test failed, the canary keeps 0%."; exit 1; }; fi
	$(KUBECTL) patch isvc $(ISVC) --type merge \
	  -p "{\"spec\": {\"predictor\": {\"canaryTrafficPercent\": $$($(RELEASE) canary.percent)}}}"
	@sleep 5
	@$(MAKE) --no-print-directory isvc-status

isvc-status:
	@$(KUBECTL) get isvc $(ISVC)
	@echo
	@$(KUBECTL) get revision -l serving.knative.dev/service=$(ISVC)-predictor
	@echo
	@echo "  traffic split:"
	@$(KUBECTL) get isvc $(ISVC) -o jsonpath='{range .status.components.predictor.traffic[*]}    {.revisionName} {.percent}%{"\t"}tag={.tag}{"\n"}{end}'

isvc-url:
	@echo "  external: $$($(KUBECTL) get isvc $(ISVC) -o jsonpath='{.status.url}')"
	@echo "  internal: $$($(KUBECTL) get isvc $(ISVC) -o jsonpath='{.status.address.url}')"
	@echo "  from the laptop: curl -s -H 'Host: $(ISVC_HOST)' $(GATEWAY)/health"

isvc-health:
	@curl -s -H "Host: $(ISVC_HOST)" $(GATEWAY)/health; echo

## The smoke test as a Job in the cluster, against the newest revision's own address.
smoke:
	@$(MAKE) --no-print-directory _job JOB=smoke \
	  ARGS="smoke --url $(ISVC_LATEST) $(if $(VERSION),--store-version $(VERSION),) --min-spread $$($(RELEASE) smoke.min_probability_spread)"

## Count which version answered N requests, sent from a Job inside the cluster. DECLARED
## overrides the expected canary share (default canary.percent; DECLARED=0 after a rollback).
split-measure:
	@$(MAKE) --no-print-directory _job JOB=split-measure \
	  ARGS="split-measure --url $(ISVC_INTERNAL) --requests $(or $(N),200) --declared $(or $(DECLARED),$$($(RELEASE) canary.percent))"

## Optional: the load test against release.yaml's load limits.
## LEVELS is a plain variable: inside $(or ...) its commas would split the list.
LEVELS ?= 1,4,16
loadtest:
	@$(MAKE) --no-print-directory _job JOB=loadtest \
	  ARGS="loadtest --url $(ISVC_INTERNAL) --requests $(or $(N),200) --concurrency-levels $(LEVELS) --max-p95-ms $$($(RELEASE) load.max_p95_ms) --max-error-rate $$($(RELEASE) load.max_error_rate)"

## Promote: remove canaryTrafficPercent, the newest revision takes 100%.
promote-canary:
	$(KUBECTL) patch isvc $(ISVC) --type json \
	  -p '[{"op": "remove", "path": "/spec/predictor/canaryTrafficPercent"}]'
	@sleep 5
	@$(MAKE) --no-print-directory isvc-status

## Roll back: the canary percentage goes to 0; the old revision, still running, takes 100%.
rollback:
	$(KUBECTL) patch isvc $(ISVC) --type merge \
	  -p '{"spec": {"predictor": {"canaryTrafficPercent": 0}}}'

## After `make rollback`: make the spec name model.replaces again (a new revision), so a
## later promote or re-apply cannot bring the candidate back. The base manifest goes in at
## canaryTrafficPercent 0: applied as it is, KServe gives 100% to the latest READY revision,
## which until the new one is up is the candidate (seen: v2 at 100% for ~8 s). The old
## revision keeps the traffic while the new one starts and passes the smoke test.
rollback-reapply:
	sed -e 's|^\(    minReplicas:\)|    canaryTrafficPercent: 0\n\1|' k8s/inferenceservice.yaml | $(KUBECTL) apply -f -
	$(KUBECTL) wait --for=condition=Ready inferenceservice/$(ISVC) --timeout=300s
	@$(MAKE) --no-print-directory smoke VERSION=$$($(RELEASE) model.replaces)
	$(KUBECTL) patch isvc $(ISVC) --type json \
	  -p '[{"op": "remove", "path": "/spec/predictor/canaryTrafficPercent"}]'
	@sleep 5
	@$(MAKE) --no-print-directory isvc-status

# Run `src/main.py $(ARGS)` as a Job from the serving image, print its log, return its result.
_job:
	-@$(KUBECTL) delete job hw4-$(JOB) --ignore-not-found >/dev/null 2>&1
	@args=$$(printf '"%s", ' $(ARGS) | sed 's/, $$//'); \
	  sed -e 's|__NAME__|hw4-$(JOB)|' -e "s|__ARGS__|$$args|" k8s/job.yaml | $(KUBECTL) apply -f - >/dev/null
	@ok=""; for _ in $$(seq 1 150); do \
	  s=$$($(KUBECTL) get job hw4-$(JOB) -o jsonpath='{.status.succeeded}' 2>/dev/null); \
	  f=$$($(KUBECTL) get job hw4-$(JOB) -o jsonpath='{.status.failed}' 2>/dev/null); \
	  if [ -n "$$s" ]; then ok=yes; break; fi; \
	  if [ -n "$$f" ]; then ok=no; break; fi; \
	  sleep 2; done; \
	  $(KUBECTL) logs job/hw4-$(JOB) 2>/dev/null | grep -v '"event": "http_request"'; \
	  $(KUBECTL) delete job hw4-$(JOB) --ignore-not-found >/dev/null; \
	  test "$$ok" = "yes" || { echo "  $(JOB) failed in the cluster (exit non-zero)."; exit 1; }

# ── R6-R8: Compose monitoring (stop the cluster first: make kind-down) ───────

PROM_URL = http://127.0.0.1:$(or $(PROMETHEUS_PORT),5660)
API_URL  = http://127.0.0.1:$(or $(API_PORT),5662)

## Start the service container (profile `api`). Needs `make image` first.
api-up:
	@docker image inspect $(IMAGE) >/dev/null 2>&1 || { echo "no $(IMAGE): make image"; exit 1; }
	@mkdir -p predictions
	docker compose --profile api up -d --wait api prometheus

api-down:
	docker compose --profile api stop api

## POST rows of a CSV (default: the held-out test split) to the API container.
traffic:
	$(PY) traffic --url $(API_URL) --from $(or $(FROM),data/processed/test.csv) \
	  $(if $(N),--limit $(N),) --rate $(or $(RATE),50) \
	  --violations-every $(or $(VIOLATIONS),0) --unknown-every $(or $(UNKNOWN),0)

metrics-show:
	@$(PY) metrics-show

slo-budget:
	@$(PY) slo-budget

alerts-check:
	docker compose run --rm --no-deps --entrypoint promtool prometheus \
	  check config /etc/prometheus/prometheus.yml

## promtool unit tests for the alert rules: no server, no clock.
alerts-test:
	docker compose run --rm --no-deps --entrypoint promtool prometheus \
	  test rules /etc/prometheus/tests/alerts_test.yml

prom-reload:
	curl -s -X POST $(PROM_URL)/-/reload && echo "reloaded"

targets:
	@curl -s $(PROM_URL)/api/v1/targets | uv run --frozen python -c "import json,sys; [print(f\"  {t['labels']['job']:<18} {t['scrapeUrl']:<32} {t['health']:<6} {t.get('lastError','')}\") for t in json.load(sys.stdin)['data']['activeTargets']]"

## The alerts Prometheus has pending or firing, as its API returns them.
alerts:
	@curl -s $(PROM_URL)/api/v1/alerts | uv run --frozen python -m json.tool

## Evidently: the training split (pinned DVC version) vs the prediction log.
drift-report:
	$(PY) drift-report
